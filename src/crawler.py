"""Async Playwright headless browser crawler with resilience and bot detection."""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from urllib.parse import urlparse

from playwright.async_api import (
    Browser,
    BrowserContext,
    Error as PlaywrightError,
    Page,
    TimeoutError as PlaywrightTimeoutError,
    async_playwright,
)

from src.config import Settings
from src.preprocessor import (
    ProcessedPage,
    clean_html_to_markdown,
    sort_and_dedupe_emails,
)
from src.schemas import CrawledPageMeta, CrawlStats

logger = logging.getLogger(__name__)

# Patterns indicating an anti-bot or access-denied interstitial page.
# We detect and log these cleanly rather than trying to bypass protections.
BOT_BLOCK_PATTERNS = re.compile(
    r"(just a moment\.\.\.|checking your browser before accessing|attention required! \| cloudflare|"
    r"cf-browser-verification|access denied|verify you are human|enable javascript and cookies to continue|"
    r"are you a robot\?|please complete the security check)",
    re.IGNORECASE,
)

BLOCKED_RESOURCE_TYPES = {"image", "media", "font"}


@dataclass
class DomainCrawlResult:
    """Aggregated crawl output and telemetry for a single target domain."""

    domain: str
    pages: list[ProcessedPage] = field(default_factory=list)
    stats: CrawlStats = field(default_factory=CrawlStats)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def combined_markdown(self) -> str:
        blocks = [
            f"=== PAGE: {p.url} ===\n{p.markdown}"
            for p in self.pages
            if p.markdown.strip()
        ]
        return "\n\n".join(blocks)


def _is_bot_blocked(status_code: int | None, title: str, html: str) -> str | None:
    if status_code == 403 and BOT_BLOCK_PATTERNS.search(html[:6000]):
        return "HTTP 403 with anti-bot challenge detected"
    if BOT_BLOCK_PATTERNS.search(title) or (
        len(html) < 25000 and BOT_BLOCK_PATTERNS.search(html)
    ):
        return "Anti-bot/interstitial challenge page detected"
    return None


class SiteCrawler:
    """Headless Chromium crawler powered by Playwright."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._playwright = None
        self._browser: Browser | None = None

    async def __aenter__(self) -> SiteCrawler:
        self._playwright = await async_playwright().start()
        launch_args = [
            "--disable-blink-features=AutomationControlled",
            "--no-sandbox",
            "--disable-dev-shm-usage",
        ]
        # Prefer explicit BROWSER_CHANNEL; otherwise try bundled Chromium, then system Chrome/Edge.
        candidates: list[str | None] = (
            [self.settings.browser_channel]
            if self.settings.browser_channel
            else [None, "chrome", "msedge"]
        )
        last_error: Exception | None = None
        for channel in candidates:
            try:
                kwargs: dict = {"headless": self.settings.headless, "args": launch_args}
                if channel:
                    kwargs["channel"] = channel
                self._browser = await self._playwright.chromium.launch(**kwargs)
                logger.info(
                    "Launched Playwright browser (%s).",
                    f"channel={channel}" if channel else "bundled chromium",
                )
                return self
            except PlaywrightError as exc:
                last_error = exc
                logger.debug(
                    "Browser launch failed for %s: %s",
                    channel or "bundled chromium",
                    str(exc).splitlines()[0],
                )
        await self._playwright.stop()
        self._playwright = None
        raise RuntimeError(
            "Could not launch Chromium, Chrome, or Edge via Playwright. "
            "Run 'playwright install chromium' or set BROWSER_CHANNEL=chrome."
        ) from last_error

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._browser is not None:
            await self._browser.close()
            self._browser = None
        if self._playwright is not None:
            await self._playwright.stop()
            self._playwright = None

    async def _create_context(self) -> BrowserContext:
        assert self._browser is not None, "SiteCrawler must be used as an async context manager."
        context = await self._browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/131.0.0.0 Safari/537.36"
            ),
            viewport={"width": 1366, "height": 900},
            locale="en-US",
            ignore_https_errors=False,
        )

        async def _route_filter(route) -> None:
            if route.request.resource_type in BLOCKED_RESOURCE_TYPES:
                await route.abort()
            else:
                await route.continue_()

        await context.route("**/*", _route_filter)
        return context

    async def _fetch_single_page(
        self,
        page: Page,
        url: str,
        root_domain: str,
        discover_links: bool,
    ) -> tuple[ProcessedPage | None, CrawledPageMeta]:
        meta = CrawledPageMeta(url=url)
        response = None
        try:
            response = await page.goto(
                url,
                wait_until="domcontentloaded",
                timeout=self.settings.page_timeout_ms,
            )
            meta.status_code = response.status if response else None

            # Wait briefly for JS-rendered SPAs without stalling on long-polling sockets.
            try:
                await page.wait_for_load_state("networkidle", timeout=5000)
            except PlaywrightTimeoutError:
                pass
            await page.wait_for_timeout(600)

            html = await page.content()
            title = await page.title()
            meta.title = title.strip()
            meta.raw_html_chars = len(html)
            meta.url = page.url

            if meta.status_code is not None and meta.status_code >= 400:
                bot_reason = _is_bot_blocked(meta.status_code, meta.title, html)
                meta.warning = (
                    bot_reason or f"HTTP {meta.status_code} returned for {url}"
                )
                return None, meta

            bot_reason = _is_bot_blocked(meta.status_code, meta.title, html)
            if bot_reason:
                meta.warning = bot_reason
                return None, meta

            processed = clean_html_to_markdown(
                html=html,
                url=page.url,
                root_domain=root_domain,
                max_chars=self.settings.max_chars_per_page,
                discover_links=discover_links,
                max_links=self.settings.max_subpages,
            )
            meta.cleaned_text_chars = processed.cleaned_text_chars
            return processed, meta

        except PlaywrightTimeoutError:
            meta.warning = f"Timeout after {self.settings.page_timeout_ms}ms on {url}"
            return None, meta
        except PlaywrightError as exc:
            first_line = str(exc).splitlines()[0][:200]
            meta.warning = f"Browser error on {url}: {first_line}"
            return None, meta
        except Exception as exc:  # noqa: BLE001
            meta.warning = f"Unexpected error on {url}: {type(exc).__name__}: {exc}"
            return None, meta

    async def crawl_domain(self, domain: str) -> DomainCrawlResult:
        """Crawl a domain's homepage and prioritized subpages safely."""
        result = DomainCrawlResult(domain=domain)
        context = await self._create_context()
        page = await context.new_page()

        visited_paths: set[str] = set()
        all_emails: list[str] = []
        all_linkedin: list[str] = []
        seen_linkedin: set[str] = set()

        try:
            homepage_url = f"https://{domain}"
            logger.info("[%s] Fetching homepage: %s", domain, homepage_url)

            home_processed, home_meta = await self._fetch_single_page(
                page,
                homepage_url,
                root_domain=domain,
                discover_links=True,
            )
            result.stats.pages.append(home_meta)
            result.stats.pages_attempted += 1

            # Fallback to http:// if https:// failed with a non-404 connection/SSL error.
            if home_processed is None and home_meta.status_code is None:
                fallback_url = f"http://{domain}"
                logger.info("[%s] Retrying over HTTP: %s", domain, fallback_url)
                home_processed, home_meta = await self._fetch_single_page(
                    page,
                    fallback_url,
                    root_domain=domain,
                    discover_links=True,
                )
                result.stats.pages.append(home_meta)
                result.stats.pages_attempted += 1

            if home_processed is None:
                msg = home_meta.warning or f"Failed to load homepage for {domain}"
                result.errors.append(msg)
                logger.warning("[%s] %s", domain, msg)
                return result

            result.pages.append(home_processed)
            result.stats.pages_succeeded += 1
            visited_paths.add(urlparse(home_processed.url).path.rstrip("/") or "/")
            all_emails.extend(home_processed.emails)
            for li_url in home_processed.linkedin_profiles:
                if li_url not in seen_linkedin:
                    seen_linkedin.add(li_url)
                    all_linkedin.append(li_url)

            # Crawl discovered high-value subpages.
            candidate_urls = home_processed.discovered_links[: self.settings.max_subpages]
            total_cleaned = home_processed.cleaned_text_chars

            for sub_url in candidate_urls:
                if total_cleaned >= self.settings.max_total_chars:
                    logger.info(
                        "[%s] Reached content budget (%d chars); skipping remaining subpages.",
                        domain,
                        self.settings.max_total_chars,
                    )
                    break

                sub_path = urlparse(sub_url).path.rstrip("/") or "/"
                if sub_path in visited_paths:
                    continue
                visited_paths.add(sub_path)

                if self.settings.request_delay_sec > 0:
                    await asyncio.sleep(self.settings.request_delay_sec)

                logger.info("[%s] Crawling subpage: %s", domain, sub_url)
                sub_processed, sub_meta = await self._fetch_single_page(
                    page,
                    sub_url,
                    root_domain=domain,
                    discover_links=False,
                )
                result.stats.pages.append(sub_meta)
                result.stats.pages_attempted += 1

                if sub_processed is None:
                    if sub_meta.warning:
                        result.warnings.append(sub_meta.warning)
                    continue

                result.pages.append(sub_processed)
                result.stats.pages_succeeded += 1
                total_cleaned += sub_processed.cleaned_text_chars
                all_emails.extend(sub_processed.emails)
                for li_url in sub_processed.linkedin_profiles:
                    if li_url not in seen_linkedin:
                        seen_linkedin.add(li_url)
                        all_linkedin.append(li_url)

        finally:
            await context.close()

        # Finalize aggregate crawl & token-reduction statistics.
        total_raw = sum(p.raw_html_chars for p in result.stats.pages)
        total_clean = sum(p.cleaned_text_chars for p in result.stats.pages)
        reduction_pct = (
            round((1.0 - (total_clean / total_raw)) * 100.0, 1)
            if total_raw > 0
            else 0.0
        )

        result.stats.total_raw_html_chars = total_raw
        result.stats.total_cleaned_chars = total_clean
        result.stats.token_reduction_pct = max(0.0, reduction_pct)
        result.stats.discovered_emails_regex = sort_and_dedupe_emails(all_emails)
        result.stats.discovered_linkedin_urls = all_linkedin

        logger.info(
            "[%s] Crawl complete: %d/%d pages succeeded, %.1f%% size reduction (%d -> %d chars).",
            domain,
            result.stats.pages_succeeded,
            result.stats.pages_attempted,
            result.stats.token_reduction_pct,
            total_raw,
            total_clean,
        )
        return result
