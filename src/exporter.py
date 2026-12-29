"""JSON and CSV exporters for enriched lead reports."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from src.schemas import CompanyLeadReport

CSV_COLUMNS = [
    "domain",
    "status",
    "company_name",
    "company_overview",
    "target_audience_icp",
    "contact_emails",
    "key_leadership",
    "data_confidence_score",
    "confidence_reasoning",
    "pages_crawled",
    "pages_attempted",
    "raw_html_chars",
    "cleaned_chars",
    "token_reduction_pct",
    "model",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "estimated_cost_usd",
    "search_enrichment_used",
    "search_provider",
    "warnings",
    "errors",
    "scraped_at",
]


def export_json(reports: list[CompanyLeadReport], output_path: Path) -> Path:
    """Write structured reports with run-level summary envelope to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_domains": len(reports),
        "succeeded": sum(1 for r in reports if r.status == "success"),
        "partial": sum(1 for r in reports if r.status == "partial"),
        "failed": sum(1 for r in reports if r.status == "failed"),
        "total_tokens": sum(r.token_usage.total_tokens for r in reports),
        "total_estimated_cost_usd": round(
            sum(r.token_usage.estimated_cost_usd for r in reports), 6
        ),
        "results": [r.model_dump() for r in reports],
    }
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return output_path


def _format_leadership_cell(report: CompanyLeadReport) -> str:
    entries: list[str] = []
    for member in report.key_leadership:
        label = f"{member.name} ({member.role})"
        if member.linkedin_url:
            label += f" - {member.linkedin_url}"
        entries.append(label)
    return " | ".join(entries)


def export_csv(reports: list[CompanyLeadReport], output_path: Path) -> Path:
    """Write a flattened spreadsheet-friendly CSV of all lead reports."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for report in reports:
            writer.writerow(
                {
                    "domain": report.domain,
                    "status": report.status,
                    "company_name": report.company_name,
                    "company_overview": report.company_overview,
                    "target_audience_icp": report.target_audience_icp,
                    "contact_emails": "; ".join(report.contact_emails),
                    "key_leadership": _format_leadership_cell(report),
                    "data_confidence_score": report.data_confidence_score,
                    "confidence_reasoning": report.confidence_reasoning,
                    "pages_crawled": report.crawl_stats.pages_succeeded,
                    "pages_attempted": report.crawl_stats.pages_attempted,
                    "raw_html_chars": report.crawl_stats.total_raw_html_chars,
                    "cleaned_chars": report.crawl_stats.total_cleaned_chars,
                    "token_reduction_pct": report.crawl_stats.token_reduction_pct,
                    "model": report.token_usage.model,
                    "prompt_tokens": report.token_usage.prompt_tokens,
                    "completion_tokens": report.token_usage.completion_tokens,
                    "total_tokens": report.token_usage.total_tokens,
                    "estimated_cost_usd": report.token_usage.estimated_cost_usd,
                    "search_enrichment_used": report.search_enrichment_used,
                    "search_provider": report.search_provider or "",
                    "warnings": " | ".join(report.warnings),
                    "errors": " | ".join(report.errors),
                    "scraped_at": report.scraped_at,
                }
            )
    return output_path
