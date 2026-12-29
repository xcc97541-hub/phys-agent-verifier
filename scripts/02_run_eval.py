#!/usr/bin/env python3
"""Run 3-arm physics agent ablation on 72 tasks with SQLite persistence & crash-resume."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml
from tqdm import tqdm

from phys_agent.benchmark.report import (
    generate_p2_figures,
    render_ablation_markdown,
    summarize_ablation_run,
)
from phys_agent.benchmark.tasks import build_benchmark_suite
from phys_agent.harness.llm_client import TransformersLocalLLMClient
from phys_agent.harness.state_machine import PhysicsAgentHarness
from phys_agent.harness.storage import AgentSQLiteStore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run P2 3-arm physics agent ablation benchmark.")
    parser.add_argument("--config", type=str, default="configs/eval_qwen7b.yaml")
    parser.add_argument("--run-id", type=str, default="qwen25_7b_72tasks_v1")
    parser.add_argument("--max-tasks", type=int, default=None, help="Optional subset limit for smoke tests.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    model_cfg = cfg["model"]
    harness_cfg = cfg["harness"]
    out_cfg = cfg["outputs"]

    suite = build_benchmark_suite()
    if args.max_tasks is not None:
        suite = suite[: args.max_tasks]

    store = AgentSQLiteStore(harness_cfg["sqlite_path"])
    store.register_run(args.run_id, model_cfg["hf_model_id"], cfg)

    llm = TransformersLocalLLMClient(
        model_id=model_cfg["hf_model_id"],
        dtype=model_cfg.get("dtype", "bfloat16"),
        do_sample=bool(model_cfg.get("do_sample", False)),
        seed=int(model_cfg.get("seed", 42)),
    )
    harness = PhysicsAgentHarness(
        llm=llm,
        max_retries=int(harness_cfg.get("max_retries", 3)),
        max_new_tokens=int(model_cfg.get("max_new_tokens", 512)),
    )

    arms = list(harness_cfg["arms"])
    t_all0 = time.perf_counter()

    for arm in arms:
        print(f"\n================ Running Arm: {arm} ({len(suite)} tasks) ================", flush=True)
        for task in tqdm(suite, desc=f"Arm={arm}", unit="task"):
            if store.has_episode(args.run_id, task["task_id"], arm):
                continue
            ep, steps = harness.run_episode(task, arm=arm)
            store.save_episode(args.run_id, ep, steps)

        # Print interim summary after each arm completes
        cur_eps = [e for e in store.fetch_episodes(args.run_id) if e["arm"] == arm]
        acc = sum(e["accuracy_passed"] for e in cur_eps) / max(len(cur_eps), 1) * 100.0
        vp = sum(e["verifier_passed"] for e in cur_eps) / max(len(cur_eps), 1) * 100.0
        print(
            f"[Arm={arm}] Done {len(cur_eps)} tasks | VerifierPass={vp:.1f}% | AccPass={acc:.1f}%",
            flush=True,
        )

    total_sec = time.perf_counter() - t_all0
    all_episodes = store.fetch_episodes(args.run_id)
    summary = summarize_ablation_run(all_episodes, model_id=model_cfg["hf_model_id"])
    summary["run_id"] = args.run_id
    summary["hardware"] = getattr(llm, "hardware_info", {})
    summary["total_wall_seconds"] = round(total_sec, 2)

    metrics_dir = Path(out_cfg["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "p2_ablation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (metrics_dir / "p2_all_episodes.json").write_text(
        json.dumps(all_episodes, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Export detailed failure trajectories (Bad Cases) from Arm 2 + Arm 1 vs Arm 2 diffs
    bad_cases = []
    for ep in all_episodes:
        if ep["arm"] == "tool_verifier_loop" and (not ep["accuracy_passed"] or not ep["verifier_passed"]):
            ep_steps = store.fetch_steps_for_episode(int(ep["episode_id"]))
            bad_cases.append({"episode": ep, "steps": ep_steps})
    (metrics_dir / "p2_bad_cases.json").write_text(
        json.dumps({"n_arm2_bad_cases": len(bad_cases), "cases": bad_cases}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    md_text = render_ablation_markdown(summary)
    Path("reports/P2_ABLATION_REPORT.md").write_text(md_text, encoding="utf-8")
    generate_p2_figures(summary, all_episodes, out_cfg["figures_dir"])
    store.close()

    print(f"\n=== P2 ABLATION COMPLETE ({total_sec:.1f}s) ===")
    print(md_text)


if __name__ == "__main__":
    main()
