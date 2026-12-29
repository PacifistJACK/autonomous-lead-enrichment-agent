"""End-to-end orchestration pipeline for autonomous lead enrichment."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from src.config import Settings
from src.crawler import SiteCrawler
from src.extractor import GeminiExtractor
from src.preprocessor import (
    normalize_domain,
    normalize_linkedin_profile_url,
    sort_and_dedupe_emails,
)
from src.schemas import CompanyLeadReport, TeamMember
from src.search import LinkedInSearchEnricher

logger = logging.getLogger(__name__)


def _merge_leadership(llm_members) -> list[TeamMember]:
    """Deduplicate leadership members and validate LinkedIn profile URLs."""
    merged: list[TeamMember] = []
    seen_names: set[str] = set()
    for m in llm_members:
        name = m.name.strip()
        if not name:
            continue
        key = name.lower()
        if key in seen_names:
            continue
        seen_names.add(key)
        li_url = (
            normalize_linkedin_profile_url(m.linkedin_url)
            if m.linkedin_url
            else None
        )
        merged.append(
            TeamMember(
                name=name,
                role=m.role.strip() or "Leadership",
                linkedin_url=li_url,
                source="website",
            )
        )
    return merged


async def enrich_domains(
    raw_domains: list[str],
    settings: Settings,
    enable_search: bool = True,
    crawl_only: bool = False,
) -> list[CompanyLeadReport]:
    """Run crawl -> clean -> LLM extract -> optional search enrich for each domain."""
    reports: list[CompanyLeadReport] = []

    extractor: GeminiExtractor | None = None
    if not crawl_only:
        if settings.gemini_api_key:
            extractor = GeminiExtractor(settings)
        else:
            logger.warning(
                "GEMINI_API_KEY is not set; running in crawl-only fallback mode. "
                "Add GEMINI_API_KEY to .env to enable LLM extraction."
            )

    enricher = LinkedInSearchEnricher(settings) if enable_search else None
    if enricher and not enricher.enabled:
        logger.info(
            "No TAVILY_API_KEY or SERPAPI_API_KEY configured; search enrichment skipped."
        )

    async with SiteCrawler(settings) as crawler:
        for raw_domain in raw_domains:
            scraped_at = datetime.now(timezone.utc).isoformat()
            try:
                domain = normalize_domain(raw_domain)
            except ValueError as exc:
                reports.append(
                    CompanyLeadReport(
                        domain=raw_domain,
                        status="failed",
                        scraped_at=scraped_at,
                        errors=[str(exc)],
                    )
                )
                continue

            # Step 1 & 2: Crawl & preprocess (isolated so failures never stop the batch).
            try:
                crawl_result = await crawler.crawl_domain(domain)
            except Exception as exc:  # noqa: BLE001
                logger.exception("[%s] Fatal crawl exception", domain)
                reports.append(
                    CompanyLeadReport(
                        domain=domain,
                        status="failed",
                        scraped_at=scraped_at,
                        errors=[f"Crawl failed: {type(exc).__name__}: {exc}"],
                    )
                )
                continue

            report = CompanyLeadReport(
                domain=domain,
                status="partial",
                scraped_at=scraped_at,
                contact_emails=crawl_result.stats.discovered_emails_regex,
                crawl_stats=crawl_result.stats,
                warnings=list(crawl_result.warnings),
                errors=list(crawl_result.errors),
            )

            if crawl_result.stats.pages_succeeded == 0 or not crawl_result.combined_markdown.strip():
                report.status = "failed"
                if not report.errors:
                    report.errors.append("No usable page content retrieved.")
                reports.append(report)
                continue

            if extractor is None:
                report.status = "partial"
                report.warnings.append(
                    "LLM extraction skipped (crawl-only mode or GEMINI_API_KEY not set)."
                )
                if crawl_result.stats.discovered_linkedin_urls:
                    report.warnings.append(
                        f"Discovered {len(crawl_result.stats.discovered_linkedin_urls)} LinkedIn profile link(s) on site."
                    )
                reports.append(report)
                continue

            # Step 3: Structured LLM extraction via Gemini + Pydantic schema.
            try:
                extraction, token_usage = extractor.extract(
                    domain=domain,
                    cleaned_markdown=crawl_result.combined_markdown,
                    regex_emails=crawl_result.stats.discovered_emails_regex,
                    discovered_linkedin_urls=crawl_result.stats.discovered_linkedin_urls,
                    max_total_chars=settings.max_total_chars,
                )
                report.company_name = extraction.company_name.strip()
                report.company_overview = extraction.company_overview.strip()
                report.target_audience_icp = extraction.target_audience_icp.strip()
                report.contact_emails = sort_and_dedupe_emails(
                    extraction.contact_emails
                    + crawl_result.stats.discovered_emails_regex
                )
                report.key_leadership = _merge_leadership(extraction.key_leadership)
                report.data_confidence_score = round(
                    max(0.0, min(1.0, float(extraction.data_confidence_score))), 2
                )
                report.confidence_reasoning = extraction.confidence_reasoning.strip()
                report.token_usage = token_usage
                report.status = "success" if not report.errors else "partial"
            except Exception as exc:  # noqa: BLE001
                logger.exception("[%s] LLM extraction failed", domain)
                report.status = "partial"
                report.errors.append(
                    f"LLM extraction failed: {type(exc).__name__}: {exc}"
                )
                reports.append(report)
                continue

            # Bonus: Optional search enrichment for founder / leadership LinkedIn URLs.
            if enricher and enricher.enabled:
                needs_search = (not report.key_leadership) or any(
                    not m.linkedin_url for m in report.key_leadership
                )
                if needs_search:
                    enriched_team, used, search_warnings = await enricher.enrich_leadership(
                        company_name=report.company_name,
                        domain=domain,
                        leadership=report.key_leadership,
                    )
                    report.key_leadership = enriched_team
                    report.search_enrichment_used = used
                    report.search_provider = enricher.provider if used else None
                    report.warnings.extend(search_warnings)

            reports.append(report)

    return reports
