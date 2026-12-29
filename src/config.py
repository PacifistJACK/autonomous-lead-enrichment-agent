"""Environment configuration and model pricing constants."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


# Approximate USD prices per 1,000,000 tokens (standard paid tier reference rates).
# Used for estimated API cost logging even when running on free-tier quota.
GEMINI_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.0-flash-lite": (0.075, 0.30),
    "gemini-1.5-flash": (0.075, 0.30),
    "gemini-1.5-pro": (1.25, 5.00),
}


def estimate_gemini_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    """Estimate USD cost for a Gemini call from token counts."""
    normalized = model.lower().removeprefix("models/")
    input_rate, output_rate = GEMINI_PRICING_PER_1M.get(normalized, (0.30, 2.50))
    for prefix, rates in GEMINI_PRICING_PER_1M.items():
        if normalized.startswith(prefix):
            input_rate, output_rate = rates
            break
    cost = (prompt_tokens / 1_000_000) * input_rate + (
        completion_tokens / 1_000_000
    ) * output_rate
    return round(cost, 6)


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    gemini_api_key: str
    gemini_model: str
    tavily_api_key: str
    serpapi_api_key: str
    max_subpages: int
    page_timeout_ms: int
    headless: bool
    browser_channel: str
    max_chars_per_page: int
    max_total_chars: int
    request_delay_sec: float

    @classmethod
    def from_env(cls, max_subpages_override: int | None = None) -> Settings:
        gemini_key = (
            os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
        ).strip()
        if gemini_key == "your_gemini_api_key_here":
            gemini_key = ""

        tavily_key = (os.getenv("TAVILY_API_KEY") or "").strip()
        serpapi_key = (os.getenv("SERPAPI_API_KEY") or "").strip()

        max_subpages = (
            max_subpages_override
            if max_subpages_override is not None
            else int(os.getenv("MAX_SUBPAGES", "5"))
        )

        return cls(
            gemini_api_key=gemini_key,
            gemini_model=(os.getenv("GEMINI_MODEL") or "gemini-2.5-flash").strip(),
            tavily_api_key=tavily_key,
            serpapi_api_key=serpapi_key,
            max_subpages=max(0, max_subpages),
            page_timeout_ms=max(5000, int(os.getenv("PAGE_TIMEOUT_MS", "25000"))),
            headless=_parse_bool(os.getenv("HEADLESS"), default=True),
            browser_channel=(os.getenv("BROWSER_CHANNEL") or "").strip(),
            max_chars_per_page=max(1000, int(os.getenv("MAX_CHARS_PER_PAGE", "8000"))),
            max_total_chars=max(2000, int(os.getenv("MAX_TOTAL_CHARS", "28000"))),
            request_delay_sec=max(0.0, float(os.getenv("REQUEST_DELAY_SEC", "1.0"))),
        )
