# Autonomous Lead Enrichment Agent

A modular Python pipeline that accepts a list of company domains, crawls their public web presence using a headless **Playwright** browser, strips HTML noise to optimize LLM tokens, extracts strictly validated **Pydantic** structured intelligence via **Google Gemini**, optionally enriches missing founder/leadership LinkedIn profiles via **Tavily** or **SerpAPI**, and exports clean **`output.json`** and **`output.csv`** reports.

---

## Features

- **Headless Browser Crawling (`src/crawler.py`)**
  - Uses async Playwright (Chromium) to render JavaScript-heavy sites.
  - Blocks heavy non-text assets (`image`, `media`, `font`) for speed and stability.
  - Automatically discovers and ranks high-value subpages (`/about`, `/company`, `/team`, `/leadership`, `/contact`, `/pricing`), with fallback probes when SPA menus hide links.
  - Detects anti-bot / Cloudflare interstitials and logs warnings cleanly instead of crashing or bypassing challenges.
- **Context Preprocessing & Token Optimization (`src/preprocessor.py`)**
  - Strips `<script>`, `<style>`, `<svg>`, `<noscript>`, `<iframe>`, `<nav>`, comments, hidden nodes, and cookie/banner overlays.
  - Preserves high-signal metadata (`<title>`, meta description, JSON-LD `Organization` snippets) and converts main content into deduplicated markdown.
  - Extracts `mailto:` / public emails (filtered against placeholders and asset names) and `linkedin.com/in/...` profile URLs directly from the DOM.
  - Reports raw HTML vs. cleaned character reduction percentage per domain.
- **Structured LLM Extraction (`src/extractor.py`, `src/schemas.py`)**
  - Uses the official `google-genai` SDK with strict Pydantic v2 `response_schema=LLMCompanyExtraction`.
  - Extracts: `company_name`, `company_overview` (2 sentences), `target_audience_icp`, `contact_emails`, `key_leadership` (name, role, LinkedIn URL), `data_confidence_score` (`0.0–1.0`), and `confidence_reasoning`.
  - Includes exponential-backoff retries (`tenacity`) on transient `429`/`5xx` errors and logs token usage + estimated API cost per domain.
- **Bonus — Search Enrichment (`src/search.py`)**
  - Uses **Tavily** (`TAVILY_API_KEY`) or **SerpAPI** (`SERPAPI_API_KEY`) to look up missing LinkedIn URLs for extracted leaders—or discover founders/executives if none were listed on the website.
  - Gracefully skips when no search API key is configured.
- **Resilience & Export (`src/pipeline.py`, `src/exporter.py`)**
  - Full per-domain error isolation so a timeout, 404, DNS error, or bot block never aborts the batch.
  - Exports both `outputs/output.json` (nested schema + run-level stats) and `outputs/output.csv` (spreadsheet-friendly flat format).

---

## Project Structure

```text
.
├── main.py                 # CLI entry point & terminal summary table
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
├── src/
│   ├── config.py           # .env loading & Gemini pricing table
│   ├── schemas.py          # Pydantic v2 models
│   ├── preprocessor.py     # HTML cleanup, link ranking, email/LinkedIn extraction
│   ├── crawler.py          # Async Playwright crawler & bot detection
│   ├── extractor.py        # Gemini structured extraction, retries & cost logging
│   ├── search.py           # Tavily / SerpAPI LinkedIn enrichment
│   ├── exporter.py         # JSON & CSV writers
│   └── pipeline.py         # End-to-end orchestrator
├── tests/
│   └── test_core.py        # Unit tests (no network/API key needed)
└── outputs/
    ├── output.json         # Sample generated JSON output
    └── output.csv          # Sample generated CSV output
```

---

## Setup Instructions

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/PacifistJACK/autonomous-lead-enrichment-agent.git
cd autonomous-lead-enrichment-agent

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
# Optional if Google Chrome or Microsoft Edge isn't already installed:
playwright install chromium
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and add your keys:

```bash
# Windows (PowerShell):
Copy-Item .env.example .env
# macOS / Linux:
# cp .env.example .env
```

Edit `.env`:

```env
# Required for LLM extraction (free tier available at https://aistudio.google.com/apikey)
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash

# Optional: enables external founder/leadership LinkedIn lookup
TAVILY_API_KEY=
SERPAPI_API_KEY=
```

---

## Usage

Run on the default assignment targets (`postman.com`, `supabase.com`, `vapi.ai`):

```bash
python main.py
```

Run on custom domains:

```bash
python main.py --domains postman.com supabase.com vapi.ai --output-dir outputs
```

Or read domains from a file (one domain per line):

```bash
python main.py --input-file domains.txt
```

Useful flags:
- `--max-pages 5` — override max subpages crawled per domain
- `--no-search` — skip Tavily/SerpAPI enrichment even if configured
- `--crawl-only` — test Playwright crawling & token reduction without calling Gemini
- `--verbose` — enable debug logging

---

## Running Tests

```bash
pytest -v
```

---

## Example Output Fields

Each entry in `outputs/output.json` contains:
- `domain`, `status` (`success` | `partial` | `failed`), `scraped_at`
- `company_name`, `company_overview`, `target_audience_icp`
- `contact_emails`, `key_leadership` (`name`, `role`, `linkedin_url`, `source`)
- `data_confidence_score` (`0.0–1.0`), `confidence_reasoning`
- `search_enrichment_used`, `search_provider`
- `token_usage` (`model`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `estimated_cost_usd`)
- `crawl_stats` (`pages_attempted`, `pages_succeeded`, `total_raw_html_chars`, `total_cleaned_chars`, `token_reduction_pct`, per-page metadata)
- `warnings`, `errors`

---

## Notes on Resilience & Ethics

- Anti-bot challenge pages (e.g., Cloudflare interstitials) are **detected and logged cleanly**; the agent does not attempt to solve or bypass CAPTCHAs.
- Public contact emails and LinkedIn URLs are strictly validated and grounded in the crawled content or search results to prevent hallucinations.
- Cost estimates use standard published per-token reference rates for the selected Gemini model so you can monitor spend even when running on free-tier quota.
