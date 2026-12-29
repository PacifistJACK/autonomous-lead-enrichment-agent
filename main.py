"""CLI entry point for the Autonomous Lead Enrichment Agent."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from src.config import Settings
from src.exporter import export_csv, export_json
from src.pipeline import enrich_domains

DEFAULT_DOMAINS = ["postman.com", "supabase.com", "vapi.ai"]


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )


def _load_domains(args: argparse.Namespace) -> list[str]:
    if args.input_file:
        path = Path(args.input_file)
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")
        domains = [
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        if not domains:
            raise ValueError(f"No domains found in {path}")
        return domains
    return list(args.domains) if args.domains else list(DEFAULT_DOMAINS)


def _print_summary(reports) -> None:
    print("\n" + "=" * 88)
    print(
        f"{'DOMAIN':<18} {'STATUS':<9} {'PAGES':<7} {'SAVED%':<8} "
        f"{'EMAILS':<7} {'LEADERS':<8} {'CONF':<6} {'TOKENS':<8} {'EST. $':<8}"
    )
    print("-" * 88)
    for r in reports:
        pages_str = f"{r.crawl_stats.pages_succeeded}/{r.crawl_stats.pages_attempted}"
        print(
            f"{r.domain:<18} {r.status:<9} {pages_str:<7} "
            f"{r.crawl_stats.token_reduction_pct:>5.1f}%  "
            f"{len(r.contact_emails):<7} {len(r.key_leadership):<8} "
            f"{r.data_confidence_score:<6.2f} {r.token_usage.total_tokens:<8} "
            f"${r.token_usage.estimated_cost_usd:<7.5f}"
        )
    print("=" * 88)
    total_tokens = sum(r.token_usage.total_tokens for r in reports)
    total_cost = sum(r.token_usage.estimated_cost_usd for r in reports)
    print(f"Total tokens: {total_tokens} | Total est. cost: ${total_cost:.5f}\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Autonomous Lead Enrichment Agent (Playwright + Gemini + Optional Search)"
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        default=None,
        help="List of target company domains (default: postman.com supabase.com vapi.ai).",
    )
    parser.add_argument(
        "--input-file",
        type=str,
        default=None,
        help="Optional text file containing one target domain per line.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory where output.json and output.csv will be saved (default: outputs).",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Maximum number of subpages to crawl per domain (overrides MAX_SUBPAGES).",
    )
    parser.add_argument(
        "--no-search",
        action="store_true",
        help="Disable Tavily/SerpAPI LinkedIn enrichment even if an API key is configured.",
    )
    parser.add_argument(
        "--crawl-only",
        action="store_true",
        help="Only run Playwright crawling and HTML preprocessing (skip LLM extraction).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _configure_logging(args.verbose)

    try:
        domains = _load_domains(args)
    except (FileNotFoundError, ValueError) as exc:
        logging.error("%s", exc)
        return 1

    settings = Settings.from_env(max_subpages_override=args.max_pages)
    output_dir = Path(args.output_dir)

    logging.info("Starting enrichment for %d domain(s): %s", len(domains), ", ".join(domains))
    reports = asyncio.run(
        enrich_domains(
            raw_domains=domains,
            settings=settings,
            enable_search=not args.no_search,
            crawl_only=args.crawl_only,
        )
    )

    json_path = export_json(reports, output_dir / "output.json")
    csv_path = export_csv(reports, output_dir / "output.csv")
    _print_summary(reports)
    logging.info("Saved JSON output to %s", json_path.resolve())
    logging.info("Saved CSV output to %s", csv_path.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
