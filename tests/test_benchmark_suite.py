"""Verify all 72 regression benchmark tasks build cleanly with finite ground truths."""

from __future__ import annotations

import math
from collections import Counter

from phys_agent.benchmark.tasks import build_benchmark_suite


def test_72_task_benchmark_integrity() -> None:
    suite = build_benchmark_suite()
    assert len(suite) == 72

    ids = [t["task_id"] for t in suite]
    assert len(set(ids)) == 72

    domains = Counter(t["domain"] for t in suite)
    tiers = Counter(t["tier"] for t in suite)
    assert domains == {"tight_binding": 18, "crystal_eos": 18, "quantum_well": 18, "heat_pde": 18}
    assert tiers == {"standard": 24, "trap_config": 24, "multi_step": 24}

    for t in suite:
        assert math.isfinite(float(t["ground_truth"]))
        assert len(t["prompt"]) > 30
