"""Unit tests for core preprocessing, schema validation, search helpers, and exporters."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from bs4 import BeautifulSoup
from pydantic import ValidationError

from src.config import estimate_gemini_cost_usd
from src.exporter import export_csv, export_json
from src.preprocessor import (
    clean_html_to_markdown,
    discover_relevant_links,
    is_valid_public_email,
    normalize_domain,
    normalize_linkedin_profile_url,
    sort_and_dedupe_emails,
)
from src.schemas import (
    CompanyLeadReport,
    LLMCompanyExtraction,
    TeamMember,
    TokenUsage,
)
from src.search import LinkedInSearchEnricher, SearchHit


def test_normalize_domain_variants() -> None:
    assert normalize_domain("postman.com") == "postman.com"
    assert normalize_domain("https://www.supabase.com/pricing?x=1") == "www.supabase.com"
    assert normalize_domain("  http://VAPI.AI/  ") == "vapi.ai"
    with pytest.raises(ValueError):
        normalize_domain("   ")
    with pytest.raises(ValueError):
        normalize_domain("not-a-domain")


def test_email_filtering_and_priority_ranking() -> None:
    raw = [
        "sales@acme-dev.io",
        "john.doe@example.com",
        "logo@2x.png",
        "abc1234567890abcdef12345678@sentry.io",
        "support@acme-dev.io",
        "contact@acme-dev.io",
        "Contact@Acme-Dev.io",
        "name@company.com",
        "founder@acme-dev.io",
    ]
    cleaned = sort_and_dedupe_emails(raw)
    assert cleaned == [
        "contact@acme-dev.io",
        "sales@acme-dev.io",
        "support@acme-dev.io",
        "founder@acme-dev.io",
    ]
    assert not is_valid_public_email("user@domain.com")
    assert not is_valid_public_email("sprite.svg@test.com")


def test_linkedin_url_normalization() -> None:
    assert (
        normalize_linkedin_profile_url(
            "https://in.linkedin.com/in/Abhinav-Asthana/?trk=public_profile"
        )
        == "https://www.linkedin.com/in/abhinav-asthana"
    )
    assert (
        normalize_linkedin_profile_url("https://www.linkedin.com/company/postman-platform")
        is None
    )


def test_html_cleaning_strips_noise_and_extracts_signals() -> None:
    html = """
    <html>
      <head>
        <title>Acme AI - Voice Agents</title>
        <meta name="description" content="Voice AI infrastructure for developers." />
        <style>.hero { color: red; } """ + ("a{color:blue;}" * 200) + """</style>
        <script>console.log('tracking noise'); """ + ("var x=1;" * 200) + """</script>
        <script type="application/ld+json">
          {"@type": "Organization", "name": "Acme AI", "email": "hello@acme-ai.dev"}
        </script>
      </head>
      <body>
        <nav><a href="/about">About</a><a href="/blog/news">Blog</a></nav>
        <div class="cookie-banner">We use cookies!</div>
        <main>
          <h1>Build Voice AI Fast</h1>
          <p>Acme AI provides low-latency voice APIs for engineering teams.</p>
          <p>Build Voice AI Fast</p>
          <svg><path d="M0 0h10v10z"/></svg>
          <ul><li>Sub-500ms latency</li><li>Simple REST &amp; WebSocket APIs</li></ul>
          <a href="https://www.linkedin.com/in/jane-smith/">Jane Smith, CEO</a>
        </main>
        <footer>
          <a href="mailto:sales@acme-ai.dev">Email Sales</a>
        </footer>
      </body>
    </html>
    """
    processed = clean_html_to_markdown(
        html=html,
        url="https://acme-ai.dev",
        root_domain="acme-ai.dev",
        max_chars=4000,
        discover_links=True,
        max_links=5,
    )
    assert processed.cleaned_text_chars < processed.raw_html_chars * 0.4
    assert "tracking noise" not in processed.markdown
    assert "We use cookies" not in processed.markdown
    assert "color: red" not in processed.markdown
    assert "# Build Voice AI Fast" in processed.markdown
    assert "sales@acme-ai.dev" in processed.emails
    assert "hello@acme-ai.dev" in processed.emails
    assert "https://www.linkedin.com/in/jane-smith" in processed.linkedin_profiles
    assert any("/about" in url for url in processed.discovered_links)
    assert not any("/blog/" in url for url in processed.discovered_links)


def test_discover_relevant_links_prioritizes_company_pages() -> None:
    html = """
    <html><body>
      <a href="/blog/2026/launch">Blog Post</a>
      <a href="/privacy-policy">Privacy</a>
      <a href="https://other.com/about">External About</a>
      <a href="/pricing">Pricing</a>
      <a href="/about-us">About Us</a>
      <a href="/contact">Contact</a>
      <a href="/team">Team</a>
    </body></html>
    """
    soup = BeautifulSoup(html, "html.parser")
    links = discover_relevant_links(soup, "https://example.io", "example.io", max_links=4)
    assert "https://example.io/about-us" in links
    assert "https://example.io/team" in links
    assert "https://example.io/contact" in links
    assert "https://example.io/pricing" in links
    assert not any("other.com" in u for u in links)
    assert not any("/blog/" in u for u in links)


def test_schema_validation_bounds_confidence_score() -> None:
    valid = LLMCompanyExtraction(
        company_name="Acme",
        company_overview="Acme builds API tools. Developers use it to ship faster.",
        target_audience_icp="Backend developers and platform teams",
        contact_emails=["sales@acme.dev"],
        key_leadership=[],
        data_confidence_score=0.82,
        confidence_reasoning="Overview and ICP clear; no leadership listed on site.",
    )
    assert valid.data_confidence_score == 0.82
    with pytest.raises(ValidationError):
        LLMCompanyExtraction(
            company_name="Acme",
            company_overview="x",
            target_audience_icp="y",
            data_confidence_score=1.5,
            confidence_reasoning="invalid",
        )


def test_search_hit_parsing_and_matching() -> None:
    hit = SearchHit(
        title="Jane Smith - Co-Founder & CEO - Vapi | LinkedIn",
        url="https://www.linkedin.com/in/jane-smith-ai/?trk=123",
        snippet="Building voice AI agents at Vapi.",
    )
    assert LinkedInSearchEnricher._matches_person_and_company(hit, "Jane Smith", "Vapi")
    member = LinkedInSearchEnricher._parse_leader_from_hit(hit, "Vapi")
    assert member is not None
    assert member.name == "Jane Smith"
    assert member.role == "Co-Founder & CEO"
    assert member.linkedin_url == "https://www.linkedin.com/in/jane-smith-ai"
    assert member.source == "search"


def test_cost_estimator_and_exporters(tmp_path: Path) -> None:
    cost = estimate_gemini_cost_usd("gemini-2.5-flash", 10_000, 1_000)
    assert cost == pytest.approx(0.0055, abs=1e-6)

    report = CompanyLeadReport(
        domain="acme.dev",
        status="success",
        scraped_at="2026-12-29T12:00:00+00:00",
        company_name="Acme",
        company_overview="Builds dev tools. Helps teams ship faster.",
        target_audience_icp="Software engineers",
        contact_emails=["hello@acme.dev"],
        key_leadership=[
            TeamMember(
                name="Jane Smith",
                role="CEO",
                linkedin_url="https://www.linkedin.com/in/jane-smith",
                source="website",
            )
        ],
        data_confidence_score=0.9,
        confidence_reasoning="All key fields verified.",
        token_usage=TokenUsage(
            model="gemini-2.5-flash",
            prompt_tokens=1000,
            completion_tokens=200,
            total_tokens=1200,
            estimated_cost_usd=0.0008,
        ),
    )
    json_path = export_json([report], tmp_path / "output.json")
    csv_path = export_csv([report], tmp_path / "output.csv")

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["total_domains"] == 1
    assert payload["succeeded"] == 1
    assert payload["results"][0]["company_name"] == "Acme"

    with csv_path.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["domain"] == "acme.dev"
    assert "Jane Smith (CEO)" in rows[0]["key_leadership"]
