"""Optional search enrichment (Tavily / SerpAPI) for founder & leader LinkedIn URLs."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import httpx

from src.config import Settings
from src.preprocessor import normalize_linkedin_profile_url
from src.schemas import TeamMember

logger = logging.getLogger(__name__)

TAVILY_ENDPOINT = "https://api.tavily.com/search"
SERPAPI_ENDPOINT = "https://serpapi.com/search.json"


@dataclass
class SearchHit:
    title: str
    url: str
    snippet: str


class LinkedInSearchEnricher:
    """Finds missing LinkedIn URLs for leadership using Tavily or SerpAPI."""

    def __init__(self, settings: Settings) -> None:
        self.tavily_api_key = settings.tavily_api_key
        self.serpapi_api_key = settings.serpapi_api_key
        if self.tavily_api_key:
            self.provider: str | None = "tavily"
        elif self.serpapi_api_key:
            self.provider = "serpapi"
        else:
            self.provider = None

    @property
    def enabled(self) -> bool:
        return self.provider is not None

    async def _search(self, client: httpx.AsyncClient, query: str, max_results: int = 5) -> list[SearchHit]:
        if self.provider == "tavily":
            resp = await client.post(
                TAVILY_ENDPOINT,
                json={
                    "api_key": self.tavily_api_key,
                    "query": query,
                    "max_results": max_results,
                    "search_depth": "basic",
                },
                timeout=15.0,
            )
            resp.raise_for_status()
            data = resp.json()
            return [
                SearchHit(
                    title=str(item.get("title", "")),
                    url=str(item.get("url", "")),
                    snippet=str(item.get("content", "")),
                )
                for item in data.get("results", [])
            ]

        if self.provider == "serpapi":
            resp = await client.get(
                SERPAPI_ENDPOINT,
                params={
                    "api_key": self.serpapi_api_key,
                    "engine": "google",
                    "q": query,
                    "num": max_results,
                },
                timeout=15.0,
            )
            resp.raise_for_status()
            data = resp.json()
            return [
                SearchHit(
                    title=str(item.get("title", "")),
                    url=str(item.get("link", "")),
                    snippet=str(item.get("snippet", "")),
                )
                for item in data.get("organic_results", [])
            ]

        return []

    @staticmethod
    def _matches_person_and_company(hit: SearchHit, name: str, company: str) -> bool:
        haystack = f"{hit.title} {hit.snippet}".lower()
        name_tokens = [t for t in re.split(r"\s+", name.lower()) if len(t) > 1]
        if not name_tokens:
            return False
        # Require at least first and last name token (or single token) in title/snippet.
        if not all(tok in haystack for tok in name_tokens[:2]):
            return False
        company_token = company.lower().split()[0] if company.strip() else ""
        if company_token and len(company_token) >= 3 and company_token not in haystack:
            return False
        return True

    @staticmethod
    def _parse_leader_from_hit(hit: SearchHit, company: str) -> TeamMember | None:
        canonical = normalize_linkedin_profile_url(hit.url)
        if not canonical:
            return None
        haystack = f"{hit.title} {hit.snippet}".lower()
        company_token = company.lower().split()[0] if company.strip() else ""
        if company_token and len(company_token) >= 3 and company_token not in haystack:
            return None

        # Common LinkedIn result format: "Name - Role - Company | LinkedIn"
        cleaned_title = re.sub(r"\s*\|\s*linkedin.*$", "", hit.title, flags=re.I).strip()
        parts = [p.strip() for p in re.split(r"\s+[-–—]\s+", cleaned_title) if p.strip()]
        if not parts:
            return None

        name = parts[0]
        if len(name) < 3 or len(name) > 60 or any(ch.isdigit() for ch in name):
            return None

        role = parts[1] if len(parts) >= 2 else "Founder / Executive"
        return TeamMember(
            name=name,
            role=role[:100],
            linkedin_url=canonical,
            source="search",
        )

    async def enrich_leadership(
        self,
        company_name: str,
        domain: str,
        leadership: list[TeamMember],
    ) -> tuple[list[TeamMember], bool, list[str]]:
        """Enrich existing leaders missing LinkedIn URLs, or discover founders if empty."""
        warnings: list[str] = []
        if not self.enabled:
            return leadership, False, warnings

        used = False
        company_label = company_name.strip() or domain
        updated = [m.model_copy() for m in leadership]

        try:
            async with httpx.AsyncClient() as client:
                # Case 1: Fill missing LinkedIn URLs for leaders extracted from the site.
                if updated:
                    for member in updated:
                        if member.linkedin_url:
                            continue
                        query = f'site:linkedin.com/in "{member.name}" "{company_label}"'
                        logger.info("[%s] Search enriching LinkedIn for %s via %s", domain, member.name, self.provider)
                        used = True
                        hits = await self._search(client, query, max_results=3)
                        for hit in hits:
                            canonical = normalize_linkedin_profile_url(hit.url)
                            if canonical and self._matches_person_and_company(hit, member.name, company_label):
                                member.linkedin_url = canonical
                                member.source = "website+search"
                                break

                # Case 2: No leadership found on website — search for founders/C-suite.
                else:
                    query = f'site:linkedin.com/in "{company_label}" (founder OR "co-founder" OR CEO OR CTO)'
                    logger.info("[%s] Discovering leadership via %s search", domain, self.provider)
                    used = True
                    hits = await self._search(client, query, max_results=5)
                    seen_urls: set[str] = set()
                    for hit in hits:
                        parsed = self._parse_leader_from_hit(hit, company_label)
                        if parsed and parsed.linkedin_url not in seen_urls:
                            seen_urls.add(parsed.linkedin_url)
                            updated.append(parsed)
                        if len(updated) >= 5:
                            break

        except httpx.HTTPStatusError as exc:
            msg = f"Search enrichment ({self.provider}) HTTP error: {exc.response.status_code}"
            logger.warning("[%s] %s", domain, msg)
            warnings.append(msg)
        except Exception as exc:  # noqa: BLE001
            msg = f"Search enrichment ({self.provider}) failed: {type(exc).__name__}: {exc}"
            logger.warning("[%s] %s", domain, msg)
            warnings.append(msg)

        return updated, used, warnings
