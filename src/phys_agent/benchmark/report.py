"""Quantitative ablation aggregation, SQLite analytics, and publication-grade figures."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "figure.dpi": 160,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

ARM_ORDER = ("bare_llm", "tool_single_shot", "tool_verifier_loop")
ARM_LABELS = {
    "bare_llm": "Arm 0: Bare LLM",
    "tool_single_shot": "Arm 1: Tool-Use (Single-Shot)",
    "tool_verifier_loop": "Arm 2: Harness + Physics Verifier",
}
TIER_ORDER = ("standard", "trap_config", "multi_step")
DOMAIN_ORDER = ("tight_binding", "crystal_eos", "quantum_well", "heat_pde")


def _rate(vals: list[int | bool]) -> float:
    return round(float(np.mean(vals)) * 100.0, 2) if vals else 0.0


def _median_rel_err_pct(episodes: list[dict[str, Any]]) -> float | None:
    errs = [float(e["rel_error"]) * 100.0 for e in episodes if e["rel_error"] is not None]
    return round(float(np.median(errs)), 3) if errs else None


def summarize_ablation_run(episodes: list[dict[str, Any]], model_id: str) -> dict[str, Any]:
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ep in episodes:
        by_arm[ep["arm"]].append(ep)

    arm_summary: dict[str, Any] = {}
    for arm in ARM_ORDER:
        eps = by_arm.get(arm, [])
        if not eps:
            continue
        init_failed = [e for e in eps if len(e["initial_violation_codes"]) > 0]
        repaired = [e for e in eps if e["repaired_after_fail"]]
        arm_summary[arm] = {
            "n_tasks": len(eps),
            "executable_rate_pct": _rate([e["executable"] for e in eps]),
            "verifier_pass_rate_pct": _rate([e["verifier_passed"] for e in eps]),
            "convergence_rate_pct": _rate([e["converged"] for e in eps]),
            "accuracy_pass_rate_pct": _rate([e["accuracy_passed"] for e in eps]),
            "median_rel_error_pct": _median_rel_err_pct(eps),
            "mean_tool_calls": round(float(np.mean([e["n_tool_calls"] for e in eps])), 2),
            "mean_retries": round(float(np.mean([e["n_retries"] for e in eps])), 2),
            "initial_failure_count": len(init_failed),
            "repaired_count": len(repaired),
            "repair_success_rate_pct": round(100.0 * len(repaired) / max(len(init_failed), 1), 2)
            if init_failed
            else 0.0,
            "mean_prompt_tokens": round(float(np.mean([e["prompt_tokens"] for e in eps])), 1),
            "mean_completion_tokens": round(float(np.mean([e["completion_tokens"] for e in eps])), 1),
            "mean_total_tokens": round(float(np.mean([e["total_tokens"] for e in eps])), 1),
            "total_tokens_sum": int(sum(e["total_tokens"] for e in eps)),
            "mean_latency_s": round(float(np.mean([e["elapsed_seconds"] for e in eps])), 2),
            "by_tier": {
                tier: {
                    "n": len([e for e in eps if e["tier"] == tier]),
                    "accuracy_pass_rate_pct": _rate([e["accuracy_passed"] for e in eps if e["tier"] == tier]),
                    "verifier_pass_rate_pct": _rate([e["verifier_passed"] for e in eps if e["tier"] == tier]),
                    "median_rel_error_pct": _median_rel_err_pct([e for e in eps if e["tier"] == tier]),
                }
                for tier in TIER_ORDER
            },
            "by_domain": {
                dom: {
                    "n": len([e for e in eps if e["domain"] == dom]),
                    "accuracy_pass_rate_pct": _rate([e["accuracy_passed"] for e in eps if e["domain"] == dom]),
                    "verifier_pass_rate_pct": _rate([e["verifier_passed"] for e in eps if e["domain"] == dom]),
                }
                for dom in DOMAIN_ORDER
            },
        }

    # Violation-code trigger & repair breakdown for Arm 2 (tool_verifier_loop)
    loop_eps = by_arm.get("tool_verifier_loop", [])
    trig_counts: Counter[str] = Counter()
    rep_counts: Counter[str] = Counter()
    acc_after_rep_counts: Counter[str] = Counter()
    for ep in loop_eps:
        for code in set(ep["initial_violation_codes"]):
            trig_counts[code] += 1
            if ep["verifier_passed"]:
                rep_counts[code] += 1
            if ep["accuracy_passed"]:
                acc_after_rep_counts[code] += 1

    violation_repair = {
        code: {
            "triggered": int(cnt),
            "verifier_repaired": int(rep_counts[code]),
            "accuracy_recovered": int(acc_after_rep_counts[code]),
            "repair_rate_pct": round(100.0 * rep_counts[code] / max(cnt, 1), 2),
        }
        for code, cnt in trig_counts.most_common()
    }

    return {
        "model_id": model_id,
        "arms": arm_summary,
        "violation_repair_breakdown": violation_repair,
    }


def render_ablation_markdown(summary: dict[str, Any]) -> str:
    arms = summary["arms"]
    lines = [
        f"# P2 Physics Agent Ablation Report (`{summary['model_id']}`)",
        "",
        "## Headline 3-Arm Comparison (72-Task Regression Benchmark)",
        "",
        "| Arm | Executable | Verifier Pass | Converged | Accuracy Pass | Median Rel Err | Mean Calls | Mean Tokens | Mean Latency (s) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARM_ORDER:
        if arm not in arms:
            continue
        a = arms[arm]
        mre = f"{a['median_rel_error_pct']:.3f}%" if a["median_rel_error_pct"] is not None else "N/A"
        lines.append(
            f"| `{ARM_LABELS[arm]}` | {a['executable_rate_pct']:.1f}% | "
            f"{a['verifier_pass_rate_pct']:.1f}% | {a['convergence_rate_pct']:.1f}% | "
            f"**{a['accuracy_pass_rate_pct']:.1f}%** | {mre} | {a['mean_tool_calls']:.2f} | "
            f"{a['mean_total_tokens']:,.0f} | {a['mean_latency_s']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Stratified Accuracy Pass Rate by Difficulty Tier",
            "",
            "| Tier | Arm 0: Bare LLM | Arm 1: Tool-Use (Single-Shot) | Arm 2: Harness + Physics Verifier |",
            "| :--- | ---: | ---: | ---: |",
        ]
    )
    for tier in TIER_ORDER:
        vals = [
            f"{arms[arm]['by_tier'][tier]['accuracy_pass_rate_pct']:.1f}%" if arm in arms else "-"
            for arm in ARM_ORDER
        ]
        lines.append(f"| `{tier}` | {vals[0]} | {vals[1]} | **{vals[2]}** |")

    vr = summary.get("violation_repair_breakdown", {})
    if vr:
        lines.extend(
            [
                "",
                "## Deterministic Verifier Violation & Self-Correction Repair Breakdown (Arm 2)",
                "",
                "| Violation Code | Triggered | Verifier Repaired | Accuracy Recovered | Repair Rate |",
                "| :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for code, row in vr.items():
            lines.append(
                f"| `{code}` | {row['triggered']} | {row['verifier_repaired']} | "
                f"{row['accuracy_recovered']} | {row['repair_rate_pct']:.1f}% |"
            )

    lines.append("")
    return "\n".join(lines)


def generate_p2_figures(
    summary: dict[str, Any],
    episodes: list[dict[str, Any]],
    figures_dir: str | Path,
) -> list[Path]:
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    arms = summary["arms"]

    # --- Fig 1: Headline 3-Arm Metrics + Tier Breakdown ---
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0))
    metrics_keys = [
        ("executable_rate_pct", "Executable"),
        ("verifier_pass_rate_pct", "Verifier Pass"),
        ("convergence_rate_pct", "Converged"),
        ("accuracy_pass_rate_pct", "Numerical Acc"),
    ]
    colors = ["#94a3b8", "#f59e0b", "#2563eb"]
    x = np.arange(len(metrics_keys))
    w = 0.25
    for idx, arm in enumerate(ARM_ORDER):
        if arm not in arms:
            continue
        vals = [arms[arm][k] for k, _ in metrics_keys]
        bars = axes[0].bar(x + (idx - 1) * w, vals, width=w, label=ARM_LABELS[arm], color=colors[idx])
        for b in bars:
            h = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, h + 1.4, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in metrics_keys])
    axes[0].set_ylim(0, 114)
    axes[0].set_ylabel("Pass Rate (%)")
    axes[0].set_title(f"3-Arm Ablation on 72 Physics Tasks ({summary['model_id']})", pad=10)
    axes[0].grid(axis="y", alpha=0.25)

    xt = np.arange(len(TIER_ORDER))
    for idx, arm in enumerate(ARM_ORDER):
        if arm not in arms:
            continue
        vals = [arms[arm]["by_tier"][t]["accuracy_pass_rate_pct"] for t in TIER_ORDER]
        bars = axes[1].bar(xt + (idx - 1) * w, vals, width=w, label=ARM_LABELS[arm], color=colors[idx])
        for b in bars:
            h = b.get_height()
            axes[1].text(b.get_x() + b.get_width() / 2, h + 1.4, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.8)
    axes[1].set_xticks(xt)
    axes[1].set_xticklabels(["Tier 1:\nStandard", "Tier 2:\nTrap Configs", "Tier 3:\nMulti-Step"])
    axes[1].set_ylim(0, 114)
    axes[1].set_ylabel("Numerical Accuracy Pass Rate (%)")
    axes[1].set_title("Accuracy Pass Rate Stratified by Difficulty Tier", pad=10)
    axes[1].grid(axis="y", alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.99))
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    p1 = out_dir / "fig01_ablation_headline.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1)

    # --- Fig 2: Log Relative Error Distribution & Accuracy-vs-Cost Pareto ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for idx, arm in enumerate(ARM_ORDER):
        eps = [e for e in episodes if e["arm"] == arm]
        errs = sorted(
            [max(float(e["rel_error"]) * 100.0, 1e-4) if e["rel_error"] is not None else 1e3 for e in eps]
        )
        if errs:
            ys = np.arange(1, len(errs) + 1) / len(errs) * 100.0
            axes[0].step(errs, ys, where="post", linewidth=2.0, label=ARM_LABELS[arm], color=colors[idx])
    axes[0].axvline(2.0, color="#dc2626", linestyle="--", linewidth=1.2, label="2% Tolerance")
    axes[0].set_xscale("log")
    axes[0].set_xlim(1e-4, 2e2)
    axes[0].set_xlabel("Relative Numerical Error (%, log scale)")
    axes[0].set_ylabel("Tasks Within Error Threshold (%)")
    axes[0].set_title("Cumulative Accuracy Profile (ECDF)")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(alpha=0.25)

    for idx, arm in enumerate(ARM_ORDER):
        if arm not in arms:
            continue
        a = arms[arm]
        axes[1].scatter(
            a["mean_total_tokens"],
            a["accuracy_pass_rate_pct"],
            s=130,
            color=colors[idx],
            label=f"{ARM_LABELS[arm]} ({a['mean_latency_s']:.1f}s/task)",
            zorder=4,
        )
        axes[1].annotate(
            f"{a['accuracy_pass_rate_pct']:.1f}%\n({a['mean_total_tokens']:.0f} tok)",
            (a["mean_total_tokens"], a["accuracy_pass_rate_pct"]),
            textcoords="offset points",
            xytext=(8, -10),
            fontsize=8,
        )
    max_tok = max((arms[a]["mean_total_tokens"] for a in ARM_ORDER if a in arms), default=1000.0)
    axes[1].set_xlim(0, max_tok * 1.28)
    axes[1].set_xlabel("Mean Total Tokens per Task (Prompt + Completion)")
    axes[1].set_ylabel("Numerical Accuracy Pass Rate (%)")
    axes[1].set_ylim(0, 108)
    axes[1].set_title("Accuracy vs. Token Cost Pareto Frontier")
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    p2 = out_dir / "fig02_error_and_pareto.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(p2)

    # --- Fig 3: Violation Trigger vs Self-Correction Repair Chart ---
    vr = summary.get("violation_repair_breakdown", {})
    if vr:
        codes = list(vr.keys())[:10]
        trig = [vr[c]["triggered"] for c in codes]
        rep = [vr[c]["verifier_repaired"] for c in codes]
        acc = [vr[c]["accuracy_recovered"] for c in codes]
        fig, ax = plt.subplots(figsize=(9.5, 4.4))
        y = np.arange(len(codes))
        ax.barh(y - 0.25, trig, height=0.25, label="Triggered", color="#94a3b8")
        ax.barh(y, rep, height=0.25, label="Verifier Repaired", color="#2563eb")
        ax.barh(y + 0.25, acc, height=0.25, label="Final Accuracy Recovered", color="#0d9488")
        ax.set_yticks(y)
        ax.set_yticklabels(codes, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel("Episode Count (Arm 2)")
        ax.set_title("Deterministic Physics Verifier: Violation Triggers vs. Self-Correction Recovery")
        ax.legend(frameon=False, fontsize=8.5)
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        p3 = out_dir / "fig03_violation_repair_matrix.png"
        fig.savefig(p3)
        plt.close(fig)
        saved.append(p3)

    # --- Fig 4: Domain x Arm Accuracy Heatmap ---
    fig, ax = plt.subplots(figsize=(8.6, 4.7))
    mat = np.zeros((len(DOMAIN_ORDER), len(ARM_ORDER)), dtype=np.float64)
    for r, dom in enumerate(DOMAIN_ORDER):
        for c, arm in enumerate(ARM_ORDER):
            if arm in arms:
                mat[r, c] = arms[arm]["by_domain"][dom]["accuracy_pass_rate_pct"]
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=100.0, aspect="auto")
    ax.set_xticks(range(len(ARM_ORDER)))
    ax.set_xticklabels(["Arm 0:\nBare LLM", "Arm 1:\nTool Single-Shot", "Arm 2:\nHarness + Verifier"], fontsize=9.5)
    ax.set_yticks(range(len(DOMAIN_ORDER)))
    ax.set_yticklabels(["Tight-Binding", "Crystal EOS (ASE)", "Quantum Well", "Thermal PDE"], fontsize=9.5)
    for r in range(len(DOMAIN_ORDER)):
        for c in range(len(ARM_ORDER)):
            val = mat[r, c]
            ax.text(c, r, f"{val:.1f}%", ha="center", va="center", color="white" if val > 55 else "black", fontweight="bold", fontsize=10)
    ax.set_title("Numerical Accuracy Pass Rate (%) by Physics Domain & Arm", pad=12)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    p4 = out_dir / "fig04_domain_arm_heatmap.png"
    fig.savefig(p4)
    plt.close(fig)
    saved.append(p4)

    return saved
