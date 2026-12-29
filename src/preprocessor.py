"""HTML cleaning, token optimization, link discovery, and contact extraction."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from urllib.parse import urljoin, urlparse, urlunparse

from bs4 import BeautifulSoup, Comment, Tag

# Tags removed entirely to eliminate non-content noise and reduce LLM tokens.
STRIP_TAGS = (
    "script",
    "style",
    "svg",
    "noscript",
    "iframe",
    "canvas",
    "video",
    "audio",
    "picture",
    "source",
    "template",
    "object",
    "embed",
    "form",
)

# Heuristics for cookie banners, modals, and repetitive promo widgets.
NOISE_CLASS_ID_PATTERN = re.compile(
    r"(cookie|consent|gdpr|onetrust|cybot|banner|popup|modal|newsletter-popup|toast|chat-widget|intercom|drift)",
    re.IGNORECASE,
)

EMAIL_REGEX = re.compile(
    r"\b[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}\b"
)

LINKEDIN_PERSON_REGEX = re.compile(
    r"https?://(?:[a-z]{2,3}\.)?(?:www\.)?linkedin\.com/in/([a-zA-Z0-9\-_%]+)",
    re.IGNORECASE,
)

LINKEDIN_COMPANY_REGEX = re.compile(
    r"https?://(?:[a-z]{2,3}\.)?(?:www\.)?linkedin\.com/company/([a-zA-Z0-9\-_%]+)",
    re.IGNORECASE,
)

IGNORED_EMAIL_DOMAINS = (
    "example.com",
    "example.org",
    "domain.com",
    "company.com",
    "yourdomain.com",
    "acme.com",
    "sentry.io",
    "sentry-next.wixpress.com",
    "wixpress.com",
    "w3.org",
    "schema.org",
    "github.com",
    "noreply.github.com",
    "email.com",
    "test.com",
    "localhost",
)

IGNORED_EMAIL_LOCAL_PARTS = {
    "name",
    "yourname",
    "you",
    "user",
    "example",
    "john",
    "jane",
    "john.doe",
    "jane.doe",
    "email",
    "username",
    "someone",
    "placeholder",
}

ASSET_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".webp",
    ".ico",
    ".woff",
    ".woff2",
    ".ttf",
    ".css",
    ".js",
    ".pdf",
    ".zip",
    ".mp4",
    ".mp3",
)

PRIORITY_EMAIL_PREFIXES = (
    "contact",
    "sales",
    "support",
    "hello",
    "info",
    "team",
    "hi",
    "help",
    "press",
    "media",
    "partnerships",
    "business",
    "security",
    "privacy",
    "legal",
    "billing",
    "careers",
)

# Keyword weights for ranking discovered internal links.
HIGH_VALUE_KEYWORDS: dict[str, int] = {
    "about": 12,
    "about-us": 12,
    "company": 12,
    "team": 12,
    "leadership": 12,
    "founders": 12,
    "people": 10,
    "who-we-are": 10,
    "our-story": 10,
    "contact": 10,
    "contact-us": 10,
    "get-in-touch": 10,
    "pricing": 8,
    "plans": 7,
    "enterprise": 6,
    "security": 5,
    "careers": 5,
    "press": 5,
    "customers": 4,
    "platform": 4,
    "product": 4,
    "support": 4,
}

EXCLUDED_PATH_KEYWORDS = (
    "/blog",
    "/docs",
    "/doc/",
    "/documentation",
    "/api/",
    "/changelog",
    "/release-notes",
    "/legal",
    "/terms",
    "/privacy",
    "/cookie",
    "/gdpr",
    "/login",
    "/log-in",
    "/signin",
    "/sign-in",
    "/signup",
    "/sign-up",
    "/auth",
    "/register",
    "/status",
    "/download",
    "/events",
    "/webinars",
    "/templates",
    "/community",
    "/forum",
    "/integrations/",
    "/solutions/",
    "/use-cases/",
)

FALLBACK_SUBPAGE_PATHS = (
    "/about",
    "/company",
    "/team",
    "/contact",
    "/pricing",
)


@dataclass
class ProcessedPage:
    """Cleaned content and extracted signals for a single HTML document."""

    url: str
    title: str = ""
    meta_description: str = ""
    markdown: str = ""
    raw_html_chars: int = 0
    cleaned_text_chars: int = 0
    emails: list[str] = field(default_factory=list)
    linkedin_profiles: list[str] = field(default_factory=list)
    linkedin_company_urls: list[str] = field(default_factory=list)
    json_ld_summary: str = ""
    discovered_links: list[str] = field(default_factory=list)


def normalize_domain(raw_domain: str) -> str:
    """Normalize a user-provided domain string into a clean hostname."""
    cleaned = raw_domain.strip()
    if not cleaned:
        raise ValueError("Empty domain provided.")
    if not cleaned.startswith(("http://", "https://")):
        cleaned = f"https://{cleaned}"
    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").lower().strip(".")
    if not host or "." not in host:
        raise ValueError(f"Invalid domain: {raw_domain!r}")
    return host


def _same_root_domain(candidate_host: str, root_domain: str) -> bool:
    cand = candidate_host.lower().removeprefix("www.")
    root = root_domain.lower().removeprefix("www.")
    return cand == root


def is_valid_public_email(email: str) -> bool:
    """Filter out placeholder, asset-like, and telemetry email addresses."""
    e = email.strip().lower().strip(".,;:()<>[]{}\"'")
    if not EMAIL_REGEX.fullmatch(e):
        return False
    if e.endswith(ASSET_EXTENSIONS):
        return False
    local, _, domain = e.partition("@")
    if not local or not domain:
        return False
    if any(
        domain == blocked or domain.endswith(f".{blocked}")
        for blocked in IGNORED_EMAIL_DOMAINS
    ):
        return False
    if local in IGNORED_EMAIL_LOCAL_PARTS:
        return False
    if re.fullmatch(r"[0-9a-f]{24,}", local):
        return False
    return True


def sort_and_dedupe_emails(emails: list[str]) -> list[str]:
    """Deduplicate emails and rank public business prefixes first."""
    seen: set[str] = set()
    valid: list[str] = []
    for raw in emails:
        e = raw.strip().lower().strip(".,;:()<>[]{}\"'")
        if e not in seen and is_valid_public_email(e):
            seen.add(e)
            valid.append(e)

    def _rank(addr: str) -> tuple[int, str]:
        local = addr.partition("@")[0]
        for idx, prefix in enumerate(PRIORITY_EMAIL_PREFIXES):
            if local == prefix or local.startswith(f"{prefix}+"):
                return (idx, addr)
        return (len(PRIORITY_EMAIL_PREFIXES), addr)

    return sorted(valid, key=_rank)


def normalize_linkedin_profile_url(url: str) -> str | None:
    """Canonicalize a personal LinkedIn URL (linkedin.com/in/<slug>)."""
    match = LINKEDIN_PERSON_REGEX.search(url)
    if not match:
        return None
    slug = match.group(1).strip("/").lower()
    if not slug or slug in {"in", "pub", "company"}:
        return None
    return f"https://www.linkedin.com/in/{slug}"


def extract_emails_from_soup_and_text(soup: BeautifulSoup, text: str) -> list[str]:
    """Extract emails from mailto: links and visible text nodes."""
    found: list[str] = []
    for link in soup.find_all("a", href=True):
        href = str(link["href"]).strip()
        if href.lower().startswith("mailto:"):
            addr = href[7:].split("?", 1)[0].strip()
            for part in re.split(r"[,;\s]+", addr):
                if part:
                    found.append(part)
    found.extend(EMAIL_REGEX.findall(text))
    return sort_and_dedupe_emails(found)


def extract_linkedin_urls(soup: BeautifulSoup, raw_html: str) -> tuple[list[str], list[str]]:
    """Extract canonical personal and company LinkedIn URLs from links and markup."""
    people: list[str] = []
    companies: list[str] = []
    seen_people: set[str] = set()
    seen_companies: set[str] = set()

    candidates: list[str] = [str(a["href"]) for a in soup.find_all("a", href=True)]
    candidates.extend(
        m.group(0) for m in LINKEDIN_PERSON_REGEX.finditer(raw_html)
    )
    candidates.extend(
        m.group(0) for m in LINKEDIN_COMPANY_REGEX.finditer(raw_html)
    )

    for raw in candidates:
        person = normalize_linkedin_profile_url(raw)
        if person and person not in seen_people:
            seen_people.add(person)
            people.append(person)
            continue
        comp_match = LINKEDIN_COMPANY_REGEX.search(raw)
        if comp_match:
            slug = comp_match.group(1).strip("/").lower()
            canonical = f"https://www.linkedin.com/company/{slug}"
            if slug and canonical not in seen_companies:
                seen_companies.add(canonical)
                companies.append(canonical)

    return people, companies


def _extract_json_ld_summary(soup: BeautifulSoup) -> str:
    """Pull high-signal Organization/Person metadata from JSON-LD script tags."""
    snippets: list[str] = []
    for script in soup.find_all("script", attrs={"type": re.compile("ld\\+json", re.I)}):
        raw = script.string or script.get_text() or ""
        if not raw.strip():
            continue
        try:
            payload = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            continue
        items = payload if isinstance(payload, list) else [payload]
        for item in items:
            if not isinstance(item, dict):
                continue
            graph = item.get("@graph")
            if isinstance(graph, list):
                items.extend(g for g in graph if isinstance(g, dict))
            item_type = str(item.get("@type", "")).lower()
            if any(k in item_type for k in ("organization", "corporation", "softwareapplication", "person")):
                slim = {
                    k: item[k]
                    for k in (
                        "@type",
                        "name",
                        "description",
                        "url",
                        "email",
                        "founder",
                        "founders",
                        "employee",
                        "sameAs",
                        "contactPoint",
                    )
                    if k in item and item[k]
                }
                if slim:
                    snippets.append(json.dumps(slim, ensure_ascii=False)[:1200])
    return "\n".join(snippets[:3])


def discover_relevant_links(
    soup: BeautifulSoup,
    base_url: str,
    root_domain: str,
    max_links: int = 5,
) -> list[str]:
    """Discover and rank relevant internal subpages from a parsed homepage."""
    if max_links <= 0:
        return []

    parsed_base = urlparse(base_url)
    base_origin = f"{parsed_base.scheme or 'https'}://{parsed_base.netloc}"
    scored: dict[str, tuple[int, int]] = {}  # url -> (score, path_depth)

    for anchor in soup.find_all("a", href=True):
        href = str(anchor["href"]).strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue

        resolved = urljoin(base_url, href)
        parsed = urlparse(resolved)
        if parsed.scheme not in {"http", "https"}:
            continue
        if not _same_root_domain(parsed.hostname or "", root_domain):
            continue

        path = parsed.path.rstrip("/") or "/"
        lower_path = path.lower()
        if lower_path == "/" or lower_path.endswith(ASSET_EXTENSIONS):
            continue
        if any(excluded in lower_path for excluded in EXCLUDED_PATH_KEYWORDS):
            continue
        # Avoid deep noisy routes (e.g. /blog/2025/01/some-post).
        depth = len([seg for seg in lower_path.split("/") if seg])
        if depth > 3:
            continue

        # Prefer clean canonical URL without query/fragment noise.
        canonical = urlunparse(
            (parsed.scheme, parsed.netloc, path, "", "", "")
        )
        anchor_text = anchor.get_text(" ", strip=True).lower()[:60]

        score = 0
        for keyword, weight in HIGH_VALUE_KEYWORDS.items():
            if re.search(rf"(?:^|/|-){re.escape(keyword)}(?:$|/|-)", lower_path):
                score = max(score, weight + 3)
            elif keyword in anchor_text:
                score = max(score, weight)

        if score <= 0:
            continue

        # Prefer shorter, cleaner top-level paths when scores tie.
        prev = scored.get(canonical)
        rank = (score, -depth)
        if prev is None or rank > prev:
            scored[canonical] = rank

    ranked_urls = [
        url
        for url, _ in sorted(scored.items(), key=lambda kv: kv[1], reverse=True)
    ]

    # Add common fallback paths if homepage DOM didn't expose enough candidates
    # (common on SPAs where links live inside collapsed JS dropdown menus).
    seen_paths = {urlparse(u).path.rstrip("/").lower() for u in ranked_urls}
    for fallback_path in FALLBACK_SUBPAGE_PATHS:
        if len(ranked_urls) >= max_links:
            break
        if fallback_path not in seen_paths:
            ranked_urls.append(urljoin(base_origin, fallback_path))
            seen_paths.add(fallback_path)

    return ranked_urls[:max_links]


def _is_hidden_or_noise(tag: Tag) -> bool:
    if not isinstance(tag, Tag) or tag.attrs is None:
        return False
    if tag.get("aria-hidden") == "true":
        return True
    style = str(tag.get("style", "")).lower().replace(" ", "")
    if "display:none" in style or "visibility:hidden" in style:
        return True
    tag_id = str(tag.get("id", ""))
    classes = " ".join(tag.get("class", []) if isinstance(tag.get("class"), list) else [])
    if NOISE_CLASS_ID_PATTERN.search(f"{tag_id} {classes}"):
        # Don't accidentally drop <main> or <body> wrappers that mention "banner" in a class.
        if tag.name not in {"html", "body", "main", "article"}:
            return True
    return False


def _soup_to_clean_markdown(root: Tag) -> str:
    """Convert meaningful DOM nodes to compact, deduplicated markdown lines."""
    lines: list[str] = []
    seen_lines: set[str] = set()

    for elem in root.find_all(
        ["h1", "h2", "h3", "h4", "p", "li", "blockquote", "td", "th"]
    ):
        # Skip nested paragraphs inside list items/blockquotes to avoid duplicates.
        if elem.name == "p" and elem.find_parent(["li", "blockquote"]):
            continue
        text = re.sub(r"\s+", " ", elem.get_text(" ", strip=True)).strip()
        if len(text) < 3:
            continue
        # Deduplicate repeated UI strings (e.g. duplicate mobile/desktop text).
        key = text.lower()
        if key in seen_lines:
            continue
        seen_lines.add(key)

        if elem.name == "h1":
            lines.append(f"# {text}")
        elif elem.name == "h2":
            lines.append(f"## {text}")
        elif elem.name in {"h3", "h4"}:
            lines.append(f"### {text}")
        elif elem.name == "li":
            lines.append(f"- {text}")
        elif elem.name == "blockquote":
            lines.append(f"> {text}")
        else:
            lines.append(text)

    # Fallback if page used purely <div>/<span> layout without semantic tags.
    if len("\n".join(lines)) < 120:
        fallback_text = re.sub(r"\n{3,}", "\n\n", root.get_text("\n", strip=True))
        for raw_line in fallback_text.splitlines():
            clean = re.sub(r"\s+", " ", raw_line).strip()
            if len(clean) >= 3 and clean.lower() not in seen_lines:
                seen_lines.add(clean.lower())
                lines.append(clean)

    return "\n".join(lines)


def _truncate_cleanly(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    truncated = text[:max_chars]
    last_newline = truncated.rfind("\n")
    if last_newline > max_chars * 0.6:
        truncated = truncated[:last_newline]
    return truncated.rstrip() + "\n[...truncated]"


def clean_html_to_markdown(
    html: str,
    url: str,
    root_domain: str,
    max_chars: int = 8000,
    discover_links: bool = False,
    max_links: int = 5,
) -> ProcessedPage:
    """Parse raw HTML, extract signals, strip boilerplate, and return compact markdown."""
    raw_len = len(html)
    soup = BeautifulSoup(html, "html.parser")

    title = ""
    if soup.title and soup.title.string:
        title = re.sub(r"\s+", " ", soup.title.string).strip()

    meta_description = ""
    meta_tag = soup.find("meta", attrs={"name": re.compile("^description$", re.I)}) or soup.find(
        "meta", attrs={"property": re.compile("^og:description$", re.I)}
    )
    if meta_tag and meta_tag.get("content"):
        meta_description = re.sub(r"\s+", " ", str(meta_tag["content"])).strip()

    # Extract high-signal structured metadata & contact links BEFORE stripping tags.
    json_ld_summary = _extract_json_ld_summary(soup)
    linkedin_profiles, linkedin_companies = extract_linkedin_urls(soup, html)
    discovered_links = (
        discover_relevant_links(soup, url, root_domain, max_links=max_links)
        if discover_links
        else []
    )
    mailto_emails = extract_emails_from_soup_and_text(soup, "")

    # Remove comments and non-content tags.
    for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
        comment.extract()
    for tag in soup.find_all(STRIP_TAGS):
        tag.decompose()

    # Keep footer text briefly to mine public emails before discarding nav boilerplate.
    footer_text = " ".join(
        f.get_text(" ", strip=True) for f in soup.find_all("footer")
    )

    for tag in list(soup.find_all(True)):
        if _is_hidden_or_noise(tag):
            tag.decompose()

    # Remove top navigation bars to avoid repeated link clutter on every subpage.
    for nav in soup.find_all(["nav", "aside"]):
        nav.decompose()

    # Prefer <main> or <article> when rich enough; otherwise use full cleaned <body>.
    body = soup.body or soup
    main_candidate = soup.find("main") or soup.find("article")
    if main_candidate is not None:
        main_md = _soup_to_clean_markdown(main_candidate)
        body_md = _soup_to_clean_markdown(body) if len(main_md) < 400 else main_md
    else:
        body_md = _soup_to_clean_markdown(body)

    # Extract emails across mailto:, cleaned body text, footer text, and JSON-LD.
    emails = sort_and_dedupe_emails(
        mailto_emails
        + EMAIL_REGEX.findall(body_md)
        + EMAIL_REGEX.findall(footer_text)
        + EMAIL_REGEX.findall(json_ld_summary)
    )

    sections: list[str] = []
    if title:
        sections.append(f"Title: {title}")
    if meta_description:
        sections.append(f"Meta Description: {meta_description}")
    if json_ld_summary:
        sections.append(f"Structured Metadata (JSON-LD):\n{json_ld_summary}")
    if body_md:
        sections.append(body_md)

    markdown = _truncate_cleanly("\n\n".join(sections), max_chars=max_chars)

    return ProcessedPage(
        url=url,
        title=title,
        meta_description=meta_description,
        markdown=markdown,
        raw_html_chars=raw_len,
        cleaned_text_chars=len(markdown),
        emails=emails,
        linkedin_profiles=linkedin_profiles,
        linkedin_company_urls=linkedin_companies,
        json_ld_summary=json_ld_summary,
        discovered_links=discovered_links,
    )
