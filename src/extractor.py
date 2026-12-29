"""Google Gemini structured output extractor with retries and token/cost tracking."""

from __future__ import annotations

import logging

from google import genai
from google.genai import types
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from src.config import Settings, estimate_gemini_cost_usd
from src.schemas import LLMCompanyExtraction, TokenUsage

logger = logging.getLogger(__name__)

SYSTEM_INSTRUCTION = """You are an accurate B2B lead enrichment analyst.
Extract structured company intelligence strictly from the provided cleaned website text.

Rules:
1. company_overview: Write a clear, concise 2-sentence summary of what the company does and its core product value.
2. target_audience_icp: Identify who the product is built for (roles, teams, or industries).
3. contact_emails: Include ONLY real public email addresses explicitly present in the provided text or discovered email hints. Never fabricate or guess an email.
4. key_leadership: Include ONLY real founders, executives, or leadership members explicitly mentioned in the text. Include linkedin_url ONLY if that exact linkedin.com/in/... URL appears in the provided text or hints; otherwise set null.
5. data_confidence_score: Score from 0.0 to 1.0 honestly based on completeness:
   - 0.85-1.0: Clear overview, ICP, contact emails, and leadership all directly verified.
   - 0.65-0.84: Strong overview & ICP, with either emails or leadership partially missing.
   - 0.40-0.64: Limited content (e.g., thin landing page, missing both emails and leadership).
   - 0.0-0.39: Mostly blocked, broken, or insufficient content.
6. Never hallucinate facts not grounded in the provided input.
"""


def _is_retryable_gemini_error(exc: BaseException) -> bool:
    text = str(exc).upper()
    retry_markers = (
        "429",
        "RESOURCE_EXHAUSTED",
        "RATE_LIMIT",
        "500",
        "502",
        "503",
        "504",
        "UNAVAILABLE",
        "INTERNAL",
        "DEADLINE_EXCEEDED",
        "TIMEOUT",
    )
    return any(marker in text for marker in retry_markers)


class GeminiExtractor:
    """Extracts strict Pydantic-validated company intelligence using Gemini."""

    def __init__(self, settings: Settings) -> None:
        if not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is not configured.")
        self.model = settings.gemini_model
        self.client = genai.Client(api_key=settings.gemini_api_key)

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1.5, min=2, max=15),
        retry=retry_if_exception(_is_retryable_gemini_error),
    )
    def _call_model(self, prompt: str):
        return self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.1,
                response_mime_type="application/json",
                response_schema=LLMCompanyExtraction,
            ),
        )

    def extract(
        self,
        domain: str,
        cleaned_markdown: str,
        regex_emails: list[str],
        discovered_linkedin_urls: list[str],
        max_total_chars: int,
    ) -> tuple[LLMCompanyExtraction, TokenUsage]:
        """Run Gemini structured extraction and return parsed result + token metrics."""
        context = cleaned_markdown[:max_total_chars]
        email_hint = ", ".join(regex_emails) if regex_emails else "None detected"
        linkedin_hint = (
            ", ".join(discovered_linkedin_urls)
            if discovered_linkedin_urls
            else "None detected"
        )

        prompt = (
            f"Target Domain: {domain}\n"
            f"Public Emails Detected via HTML/Regex: {email_hint}\n"
            f"Personal LinkedIn URLs Detected via HTML: {linkedin_hint}\n\n"
            f"Cleaned Website Content:\n{context}"
        )

        logger.info(
            "[%s] Calling Gemini (%s) with %d chars of cleaned context.",
            domain,
            self.model,
            len(prompt),
        )
        response = self._call_model(prompt)

        # Prefer SDK-parsed Pydantic object; fallback to strict JSON validation.
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, LLMCompanyExtraction):
            extraction = parsed
        elif isinstance(parsed, dict):
            extraction = LLMCompanyExtraction.model_validate(parsed)
        else:
            raw_text = (response.text or "").strip()
            extraction = LLMCompanyExtraction.model_validate_json(raw_text)

        meta = getattr(response, "usage_metadata", None)
        prompt_tokens = int(getattr(meta, "prompt_token_count", 0) or 0)
        completion_tokens = int(getattr(meta, "candidates_token_count", 0) or 0)
        total_tokens = int(
            getattr(meta, "total_token_count", 0)
            or (prompt_tokens + completion_tokens)
        )
        cost_usd = estimate_gemini_cost_usd(
            model=self.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

        usage = TokenUsage(
            model=self.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=cost_usd,
        )
        logger.info(
            "[%s] Extraction done: confidence=%.2f, tokens=%d (est. $%.5f)",
            domain,
            extraction.data_confidence_score,
            total_tokens,
            cost_usd,
        )
        return extraction, usage
