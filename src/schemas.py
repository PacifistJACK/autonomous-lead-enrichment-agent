"""Pydantic v2 schemas for structured LLM extraction and pipeline outputs."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class LLMTeamMember(BaseModel):
    """Leadership or team member as extracted directly by the LLM."""

    name: str = Field(description="Full name of the leader or team member.")
    role: str = Field(
        description="Job title or role (e.g., 'Co-Founder & CEO', 'CTO')."
    )
    linkedin_url: Optional[str] = Field(
        default=None,
        description="Exact personal LinkedIn profile URL (linkedin.com/in/...) if present in the source text, else null.",
    )


class LLMCompanyExtraction(BaseModel):
    """Strict structured output schema enforced on Gemini."""

    company_name: str = Field(description="Official company or brand name.")
    company_overview: str = Field(
        description="Concise 2-sentence summary explaining what the company builds and the value it provides."
    )
    target_audience_icp: str = Field(
        description="Ideal Customer Profile (ICP): specific roles, teams, or industries the product is built for."
    )
    contact_emails: list[str] = Field(
        default_factory=list,
        description="Public/generic email addresses explicitly present in the text (e.g., contact@, sales@, support@). Do not invent emails.",
    )
    key_leadership: list[LLMTeamMember] = Field(
        default_factory=list,
        description="Founders, executives, or leadership team members explicitly mentioned in the text. Do not guess names.",
    )
    data_confidence_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Score from 0.0 to 1.0 reflecting completeness and reliability of the extracted fields.",
    )
    confidence_reasoning: str = Field(
        description="Brief 1-sentence justification for the confidence score, noting any missing information."
    )


class TeamMember(BaseModel):
    """Enriched leadership entry combining website extraction and optional search."""

    name: str
    role: str
    linkedin_url: Optional[str] = None
    source: Literal["website", "search", "website+search"] = "website"


class TokenUsage(BaseModel):
    """LLM token consumption and estimated cost for a single domain."""

    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


class CrawledPageMeta(BaseModel):
    """Metadata and preprocessing statistics for a single crawled URL."""

    url: str
    status_code: Optional[int] = None
    title: str = ""
    raw_html_chars: int = 0
    cleaned_text_chars: int = 0
    warning: Optional[str] = None


class CrawlStats(BaseModel):
    """Aggregate crawl and token-optimization metrics for a domain."""

    pages_attempted: int = 0
    pages_succeeded: int = 0
    total_raw_html_chars: int = 0
    total_cleaned_chars: int = 0
    token_reduction_pct: float = 0.0
    discovered_emails_regex: list[str] = Field(default_factory=list)
    discovered_linkedin_urls: list[str] = Field(default_factory=list)
    pages: list[CrawledPageMeta] = Field(default_factory=list)


class CompanyLeadReport(BaseModel):
    """Final enriched output record per target company domain."""

    domain: str
    status: Literal["success", "partial", "failed"]
    scraped_at: str
    company_name: str = ""
    company_overview: str = ""
    target_audience_icp: str = ""
    contact_emails: list[str] = Field(default_factory=list)
    key_leadership: list[TeamMember] = Field(default_factory=list)
    data_confidence_score: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence_reasoning: str = ""
    search_enrichment_used: bool = False
    search_provider: Optional[str] = None
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    crawl_stats: CrawlStats = Field(default_factory=CrawlStats)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
