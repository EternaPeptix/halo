#!/usr/bin/env python3
"""Discover and audit multi-turn math, cybersecurity, and cryptography RL environments via Firecrawl v2."""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from halo.env import env_str
from halo.log import configure_root_logging

logger = logging.getLogger(__name__)

DEFAULT_FIRECRAWL_BASE_URL = "https://api.firecrawl.dev/v2"
DEFAULT_API_KEY_ENV = "FIRECRAWL_API_KEY"
REPO_ROOT = Path(__file__).resolve().parents[2]


def _default_out_json() -> Path:
    brain_root = Path.home() / ".gemini" / "antigravity" / "brain"
    if brain_root.is_dir():
        matches = sorted(brain_root.glob("*/scratch"))
        if matches:
            return matches[-1] / "firecrawl_rl_envs_catalog.json"
    return Path("data/firecrawl_rl_envs_catalog.json")


DEFAULT_OUT_JSON = _default_out_json()

DEFAULT_DOMAIN_QUERIES: tuple[tuple[str, str], ...] = (
    ("multi_turn_hubs", "PrimeIntellect-ai verifiers OR prime-environments multi-turn RL environments github"),
    ("multi_turn_hubs", "NousResearch atropos RL environments tool use github"),
    ("multi_turn_hubs", "open-thought reasoning-gym procedural verifiable RL environments github"),
    ("multi_turn_hubs", "axon-rl gem OR SkyRL agentic multi-turn RL environment github"),
    ("cybersecurity", "sunblaze-ucb cybergym OR SEC-bench OR BountyBench vulnerability patch RL sandbox github"),
    ("cybersecurity", "Cybench OR NYU-CTF-Bench OR InterCode OR EnIGMA multi-turn CTF agent environment github"),
    ("cybersecurity", "huggingface datasets multi-turn cybersecurity CTF exploit patch verification"),
    ("cybersecurity", "CVE exploit PoC patch verification RL environment agentic sandbox github"),
    ("cryptography", "cryptography CTF RL benchmark OR CryptoBench OR Cryptohack python sagemath agent github"),
    (
        "cryptography",
        "zero-knowledge ZK circuit OR EVM smart contract foundry exploit audit benchmark evmbench github",
    ),
    ("cryptography", "binary reverse engineering Ghidra objdump angr LLM agent RL benchmark github"),
    ("mathematics", "Lean 4 theorem proving RL environment LeanDojo OR Pantograph OR Kimina-Lean-Server github"),
    ("mathematics", "STP self-play theorem proving Lean 4 OR Lean4 REPL environment github"),
    ("mathematics", "tool-integrated reasoning math RL environment Python SymPy verifiable reward github"),
)

_GITHUB_NOISE_SECTIONS = frozenset(
    {"activity", "issues", "pulls", "commits", "stargazers", "forks", "actions", "releases", "wiki", "discussions"}
)
_LICENSE_RE = re.compile(
    r"\b(Apache[- ]2\.0|MIT License|BSD[- ]3[- ]Clause|BSD[- ]2[- ]Clause|GPL[- ]?v?[23]|AGPL|CC[- ]BY[- ]4\.0)\b",
    re.I,
)
_CONTAMINATION_RE = re.compile(
    r"\b(swe[-_ ]bench(?:[-_ ]verified)?|cybench|nyu[-_ ]ctf|minif2f|aime[-_ ]?202[456]|math[-_ ]?500|humaneval)\b",
    re.I,
)
_TOOL_PATTERNS: dict[str, re.Pattern[str]] = {
    "python": re.compile(r"\b(python3?|pytest|sympy|interpreter|repl|run_python)\b", re.I),
    "bash": re.compile(r"\b(bash|shell|terminal|subprocess|command[-_ ]?line|cli)\b", re.I),
    "lean4": re.compile(r"\b(lean\s*4|lean4|lake|mathlib|pantograph|kimina|leandojo|tactic)\b", re.I),
    "sagemath": re.compile(r"\b(sagemath|sage\b|pycryptodome|z3[- ]?solver|circom|halo2|arkworks)\b", re.I),
    "foundry": re.compile(r"\b(foundry|forge\b|anvil\b|cast\b|solidity|evm\b)\b", re.I),
    "gdb_objdump": re.compile(r"\b(ghidra|objdump|radare2|r2\b|gdb\b|angr\b|ida\b|pwntools|elf\b)\b", re.I),
    "modal": re.compile(r"\bmodal\b", re.I),
}
_DOCKER_COMPOSE_RE = re.compile(
    r"\b(docker[- ]compose|docker compose|docker-in-docker|dind|privileged container)\b", re.I
)
_SINGLE_CONTAINER_RE = re.compile(r"\b(dockerfile|docker run|containerized|apptainer|podman|sandbox)\b", re.I)
_PROCEDURAL_RE = re.compile(
    r"\b(procedural(?:ly)?|synthetic(?:ally)? generated|infinite tasks|dynamic generator|random seed|curriculum)\b",
    re.I,
)
_MULTITURN_RE = re.compile(
    r"\b(multi[- ]?turn|tool[- ]?use|tool[- ]?call(?:ing)?|repl|interactive environment|environment loop|agentic)\b",
    re.I,
)
_HIGH_PRIORITY_HOSTS = ("github.com", "huggingface.co", "arxiv.org", "docs.")


def read_api_key(env_name: str = DEFAULT_API_KEY_ENV, dotenv_path: Path = REPO_ROOT / ".env") -> str | None:
    """Read an API key from process env or gitignored ``.env`` without logging its value."""
    val = env_str(env_name)
    if val:
        return val
    if dotenv_path.is_file():
        for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == env_name:
                cleaned = v.strip().strip('"').strip("'").strip()
                if cleaned:
                    return cleaned
    return None


def canonicalize_repo_or_page_url(raw_url: str) -> str | None:
    """Normalize search hit URLs, collapsing noisy GitHub sub-tabs into repo roots."""
    url = (raw_url or "").strip()
    if not url:
        return None
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None
    host = parsed.netloc.lower()
    parts = [p for p in parsed.path.split("/") if p]

    if host == "github.com":
        if len(parts) < 2:
            return None
        owner, repo = parts[0], parts[1]
        if owner.lower() in ("topics", "search", "explore", "marketplace", "orgs", "users", "settings"):
            return None
        if len(parts) >= 3 and parts[2].lower() in _GITHUB_NOISE_SECTIONS:
            return f"https://github.com/{owner}/{repo}"
        if len(parts) >= 5 and parts[2] in ("tree", "blob"):
            subpath = "/".join(parts[4:])
            if subpath.startswith("environments/"):
                pkg_parts = parts[4:6]
                return f"https://github.com/{owner}/{repo}/tree/{parts[3]}/{'/'.join(pkg_parts)}"
            return f"https://github.com/{owner}/{repo}"
        return f"https://github.com/{owner}/{repo}"

    if host in ("huggingface.co", "www.huggingface.co"):
        if len(parts) >= 3 and parts[0] == "datasets":
            return f"https://huggingface.co/datasets/{parts[1]}/{parts[2]}"
        if len(parts) >= 2:
            return f"https://huggingface.co/{parts[0]}/{parts[1]}"

    clean_path = "/" + "/".join(parts) if parts else ""
    return f"https://{host}{clean_path}"


def analyze_scraped_markdown(
    *,
    url: str,
    title: str,
    snippet: str,
    markdown: str,
    domains: list[str],
) -> dict[str, Any]:
    """Extract Halo RL integration, tool-use, portability, and contamination signals from scraped text."""
    blob = "\n".join([url, title, snippet, markdown[:20000]])
    detected_tools = sorted(name for name, pat in _TOOL_PATTERNS.items() if pat.search(blob))
    is_procedural = bool(_PROCEDURAL_RE.search(blob))
    is_multiturn = bool(_MULTITURN_RE.search(blob)) or any(
        t in detected_tools for t in ("python", "bash", "lean4", "foundry", "gdb_objdump")
    )
    requires_dind = bool(_DOCKER_COMPOSE_RE.search(blob))
    uses_container = requires_dind or bool(_SINGLE_CONTAINER_RE.search(blob))

    if requires_dind:
        halo_portability = "low"
    elif uses_container:
        halo_portability = "medium"
    else:
        halo_portability = "high"

    lic_match = _LICENSE_RE.search(blob)
    contam_hits = sorted({m.group(0).lower() for m in _CONTAMINATION_RE.finditer(blob)})

    excerpt_lines = [
        ln.strip()
        for ln in markdown.splitlines()
        if ln.strip()
        and not ln.strip().startswith(("[Skip to content]", "You signed in", "![", "[!["))
        and len(ln.strip()) >= 25
    ]
    summary_excerpt = " ".join(excerpt_lines[:5])[:500]

    return {
        "url": url,
        "title": title,
        "domains": sorted(set(domains)),
        "snippet": snippet,
        "is_procedural": is_procedural,
        "is_multiturn_tool": is_multiturn,
        "requires_docker_in_docker": requires_dind,
        "uses_container": uses_container,
        "halo_portability": halo_portability,
        "detected_tools": detected_tools,
        "license_hint": lic_match.group(1) if lic_match else None,
        "contamination_caution": contam_hits,
        "markdown_chars": len(markdown),
        "summary_excerpt": summary_excerpt,
    }


@dataclass
class FirecrawlClient:
    """Lightweight Firecrawl v2 search & markdown scrape client with rate-limit backoff."""

    api_key: str
    base_url: str = DEFAULT_FIRECRAWL_BASE_URL
    timeout: float = 30.0
    min_interval_s: float = 2.0
    initial_backoff_s: float = 6.0
    transport: httpx.BaseTransport | None = None
    _client: httpx.Client = field(init=False, repr=False)
    _last_call_ts: float = field(default=0.0, init=False, repr=False)
    total_credits_used: int = 0

    def __post_init__(self) -> None:
        self._client = httpx.Client(
            base_url=self.base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            timeout=self.timeout,
            transport=self.transport,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> FirecrawlClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _pace(self) -> None:
        if self.min_interval_s > 0.0 and self._last_call_ts > 0.0:
            elapsed = time.monotonic() - self._last_call_ts
            if elapsed < self.min_interval_s:
                time.sleep(self.min_interval_s - elapsed)
        self._last_call_ts = time.monotonic()

    def _post_with_retry(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        delay = self.initial_backoff_s
        for attempt in range(5):
            self._pace()
            resp = self._client.post(path, json=body)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < 4:
                retry_after = resp.headers.get("Retry-After")
                wait_s = max(delay, float(retry_after)) if retry_after and retry_after.isdigit() else delay
                time.sleep(wait_s)
                delay = max(delay * 2.0, 1.0)
                continue
            resp.raise_for_status()
            return dict(resp.json())
        raise RuntimeError(f"Firecrawl request failed after retries: POST {path}")

    def get_credit_usage(self) -> dict[str, Any]:
        resp = self._client.get("/team/credit-usage")
        resp.raise_for_status()
        payload = resp.json()
        return dict(payload.get("data") or payload)

    def search(self, query: str, *, limit: int = 6) -> list[dict[str, Any]]:
        payload = self._post_with_retry("/search", {"query": query, "limit": limit})
        self.total_credits_used += int(payload.get("creditsUsed") or 0)
        raw_data = payload.get("data")
        if isinstance(raw_data, dict):
            web_hits = raw_data.get("web") or []
        elif isinstance(raw_data, list):
            web_hits = raw_data
        else:
            web_hits = []
        return [dict(item) for item in web_hits if isinstance(item, dict)]

    def scrape_markdown(self, url: str) -> dict[str, Any]:
        payload = self._post_with_retry("/scrape", {"url": url, "formats": ["markdown"], "onlyMainContent": True})
        self.total_credits_used += int(payload.get("creditsUsed") or 1)
        data = dict(payload.get("data") or {})
        return {
            "markdown": str(data.get("markdown") or ""),
            "metadata": dict(data.get("metadata") or {}),
        }


def run_discovery(
    client: FirecrawlClient,
    *,
    queries: tuple[tuple[str, str], ...] = DEFAULT_DOMAIN_QUERIES,
    per_query_limit: int = 6,
    max_scrapes: int = 22,
    extra_urls: tuple[tuple[str, str], ...] = (),
) -> dict[str, Any]:
    """Search across domains, rank/deduplicate candidate URLs, scrape top targets, and return catalog."""
    credits_before = None
    try:
        credits_before = client.get_credit_usage()
    except Exception as exc:
        logger.warning("Could not query initial Firecrawl credit usage: %s", exc)

    candidates: dict[str, dict[str, Any]] = {}
    search_logs: list[dict[str, Any]] = []

    for domain, query in queries:
        hits = client.search(query, limit=per_query_limit)
        search_logs.append({"domain": domain, "query": query, "hit_count": len(hits)})
        for pos, hit in enumerate(hits):
            canon = canonicalize_repo_or_page_url(str(hit.get("url") or ""))
            if not canon:
                continue
            entry = candidates.setdefault(
                canon,
                {
                    "url": canon,
                    "title": str(hit.get("title") or "").strip(),
                    "snippet": str(hit.get("description") or hit.get("snippet") or "").strip(),
                    "domains": set(),
                    "score": 0.0,
                },
            )
            entry["domains"].add(domain)
            host_bonus = 3.0 if any(h in canon for h in _HIGH_PRIORITY_HOSTS) else 0.0
            entry["score"] += max(1, per_query_limit - pos) + host_bonus
            if not entry["title"] and hit.get("title"):
                entry["title"] = str(hit["title"]).strip()
            if not entry["snippet"] and (hit.get("description") or hit.get("snippet")):
                entry["snippet"] = str(hit.get("description") or hit.get("snippet") or "").strip()

    for domain, raw_url in extra_urls:
        canon = canonicalize_repo_or_page_url(raw_url)
        if not canon:
            continue
        entry = candidates.setdefault(
            canon,
            {"url": canon, "title": "", "snippet": "", "domains": set(), "score": 0.0},
        )
        entry["domains"].add(domain)
        entry["score"] += 100.0

    ranked = sorted(candidates.values(), key=lambda item: (-item["score"], item["url"]))
    scraped_entries: list[dict[str, Any]] = []
    scrape_errors: list[dict[str, str]] = []

    for cand in ranked[: max(0, max_scrapes)]:
        url = cand["url"]
        try:
            res = client.scrape_markdown(url)
            analysis = analyze_scraped_markdown(
                url=url,
                title=cand["title"] or str(res["metadata"].get("title") or ""),
                snippet=cand["snippet"] or str(res["metadata"].get("description") or ""),
                markdown=res["markdown"],
                domains=sorted(cand["domains"]),
            )
            analysis["search_score"] = round(cand["score"], 2)
            scraped_entries.append(analysis)
        except Exception as exc:
            scrape_errors.append({"url": url, "error": str(exc)})

    credits_after = None
    try:
        credits_after = client.get_credit_usage()
    except Exception as exc:
        logger.warning("Could not query final Firecrawl credit usage: %s", exc)

    by_domain: dict[str, int] = defaultdict(int)
    for item in scraped_entries:
        for d in item["domains"]:
            by_domain[d] += 1

    return {
        "queries_executed": len(queries),
        "unique_candidates_found": len(candidates),
        "scraped_count": len(scraped_entries),
        "scrape_errors": scrape_errors,
        "credits_before": credits_before,
        "credits_after": credits_after,
        "reported_credits_used": client.total_credits_used,
        "scraped_by_domain": dict(by_domain),
        "search_logs": search_logs,
        "environments": scraped_entries,
        "unscraped_candidates": [
            {
                "url": c["url"],
                "title": c["title"],
                "domains": sorted(c["domains"]),
                "score": round(c["score"], 2),
            }
            for c in ranked[max(0, max_scrapes) :]
        ],
    }


def main() -> None:
    configure_root_logging()
    ap = argparse.ArgumentParser(description="Discover math/cyber/crypto RL environments with Firecrawl v2.")
    ap.add_argument("--api-key-env", default=DEFAULT_API_KEY_ENV)
    ap.add_argument("--per-query-limit", type=int, default=6)
    ap.add_argument("--max-scrapes", type=int, default=22)
    ap.add_argument("--extra-url", action="append", default=[], help="Optional extra 'domain=url' entries to scrape.")
    ap.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    ap.add_argument("--dry-run", action="store_true", help="Print planned queries without calling Firecrawl.")
    args = ap.parse_args()

    extra_pairs: list[tuple[str, str]] = []
    for raw in args.extra_url:
        if "=" in raw:
            dom, url = raw.split("=", 1)
            extra_pairs.append((dom.strip(), url.strip()))
        else:
            extra_pairs.append(("multi_turn_hubs", raw.strip()))

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "per_query_limit": args.per_query_limit,
                    "max_scrapes": args.max_scrapes,
                    "queries": [{"domain": d, "query": q} for d, q in DEFAULT_DOMAIN_QUERIES],
                    "extra_urls": extra_pairs,
                },
                indent=2,
            )
        )
        return

    api_key = read_api_key(args.api_key_env)
    if not api_key:
        raise RuntimeError(f"Set {args.api_key_env} in environment or .env before calling Firecrawl.")

    with FirecrawlClient(api_key=api_key) as client:
        catalog = run_discovery(
            client,
            per_query_limit=args.per_query_limit,
            max_scrapes=args.max_scrapes,
            extra_urls=tuple(extra_pairs),
        )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    summary = {
        "out_json": str(out_path),
        "queries_executed": catalog["queries_executed"],
        "unique_candidates_found": catalog["unique_candidates_found"],
        "scraped_count": catalog["scraped_count"],
        "scrape_error_count": len(catalog["scrape_errors"]),
        "credits_before": catalog["credits_before"],
        "credits_after": catalog["credits_after"],
        "scraped_by_domain": catalog["scraped_by_domain"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
