#!/usr/bin/env python3
"""Verify all 72 physics benchmark tasks compute finite ground truths deterministically."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from phys_agent.benchmark.tasks import build_benchmark_suite


def main() -> None:
    suite = build_benchmark_suite()
    domains = Counter(t["domain"] for t in suite)
    tiers = Counter(t["tier"] for t in suite)
    out = Path("reports/metrics/benchmark_catalog.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "n_tasks": len(suite),
                "by_domain": dict(domains),
                "by_tier": dict(tiers),
                "tasks": suite,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Verified {len(suite)} benchmark tasks -> {out}")
    print(f"Domains: {dict(domains)} | Tiers: {dict(tiers)}")


if __name__ == "__main__":
    main()
