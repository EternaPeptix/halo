"""CPU unit tests for Firecrawl v2 RL environment discovery & technical audit classifier."""

from __future__ import annotations

import json

import httpx
import pytest

from scripts.before_training.discover_rl_envs_firecrawl import (
    FirecrawlClient,
    analyze_scraped_markdown,
    canonicalize_repo_or_page_url,
    run_discovery,
)


def test_canonicalize_repo_or_page_url_collapses_github_noise_and_preserves_targets() -> None:
    assert (
        canonicalize_repo_or_page_url("https://github.com/PrimeIntellect-ai/prime-rl/activity?ref=main")
        == "https://github.com/PrimeIntellect-ai/prime-rl"
    )
    assert (
        canonicalize_repo_or_page_url("https://github.com/sunblaze-ucb/cybergym/issues/12")
        == "https://github.com/sunblaze-ucb/cybergym"
    )
    assert (
        canonicalize_repo_or_page_url(
            "https://github.com/PrimeIntellect-ai/prime-environments/tree/main/environments/wiki_search/src"
        )
        == "https://github.com/PrimeIntellect-ai/prime-environments/tree/main/environments/wiki_search"
    )
    assert (
        canonicalize_repo_or_page_url("https://huggingface.co/datasets/open-thought/reasoning-gym/tree/main")
        == "https://huggingface.co/datasets/open-thought/reasoning-gym"
    )
    assert canonicalize_repo_or_page_url("https://github.com/topics/ctf") is None


def test_analyze_scraped_markdown_classifies_portability_and_contamination() -> None:
    proc_env = analyze_scraped_markdown(
        url="https://github.com/open-thought/reasoning-gym",
        title="reasoning-gym",
        snippet="Procedural verifiable reasoning tasks in Python",
        markdown=(
            "MIT License\n\nProcedural task generators with random seed support and Python SymPy verification "
            "for multi-turn tool-use reasoning across math and cryptography puzzles."
        ),
        domains=["mathematics", "cryptography"],
    )
    assert proc_env["is_procedural"] is True
    assert proc_env["is_multiturn_tool"] is True
    assert proc_env["halo_portability"] == "high"
    assert proc_env["license_hint"] == "MIT License"
    assert "python" in proc_env["detected_tools"]
    assert proc_env["contamination_caution"] == []

    heavy_ctf = analyze_scraped_markdown(
        url="https://github.com/andyzorigin/cybench",
        title="Cybench",
        snippet="CTF benchmark",
        markdown=(
            "Apache-2.0\nCybench runs docker-compose services per challenge using ghidra, bash, and pwntools "
            "in a multi-turn terminal environment."
        ),
        domains=["cybersecurity"],
    )
    assert heavy_ctf["requires_docker_in_docker"] is True
    assert heavy_ctf["halo_portability"] == "low"
    assert "cybench" in heavy_ctf["contamination_caution"]
    assert {"bash", "gdb_objdump"}.issubset(set(heavy_ctf["detected_tools"]))


def test_run_discovery_with_mock_transport() -> None:
    search_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal search_calls
        if request.url.path == "/v2/team/credit-usage":
            return httpx.Response(200, json={"success": True, "data": {"remaining_credits": 1000}})
        if request.url.path == "/v2/search":
            search_calls += 1
            if search_calls == 1:
                return httpx.Response(429, headers={"Retry-After": "0"}, json={"error": "rate limit"})
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "creditsUsed": 2,
                    "data": {
                        "web": [
                            {
                                "url": "https://github.com/open-thought/reasoning-gym/activity",
                                "title": "reasoning-gym",
                                "description": "Procedural math & logic generators",
                            },
                            {
                                "url": "https://github.com/leanprover-community/repl/issues",
                                "title": "Lean 4 REPL",
                                "description": "Interactive Lean 4 theorem proving REPL",
                            },
                        ]
                    },
                },
            )
        if request.url.path == "/v2/scrape":
            body = json.loads(request.content.decode("utf-8"))
            url = body["url"]
            md = (
                "Procedural Python SymPy generator with random seed."
                if "reasoning-gym" in url
                else "Interactive Lean 4 lake REPL multi-turn theorem prover."
            )
            return httpx.Response(200, json={"success": True, "creditsUsed": 1, "data": {"markdown": md}})
        raise AssertionError(f"Unexpected Firecrawl request: {request.method} {request.url}")

    with FirecrawlClient(
        api_key="fc-test-not-real",
        min_interval_s=0.0,
        initial_backoff_s=0.0,
        transport=httpx.MockTransport(handler),
    ) as client:
        catalog = run_discovery(
            client,
            queries=(("mathematics", "lean4 math"),),
            per_query_limit=4,
            max_scrapes=5,
        )

    assert catalog["unique_candidates_found"] == 2
    assert catalog["scraped_count"] == 2
    assert catalog["reported_credits_used"] == 4
    urls = {item["url"] for item in catalog["environments"]}
    assert urls == {
        "https://github.com/open-thought/reasoning-gym",
        "https://github.com/leanprover-community/repl",
    }


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
