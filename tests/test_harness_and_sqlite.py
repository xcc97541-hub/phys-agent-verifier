"""Integration tests for pure-Python agent state machine, self-correction loop, and SQLite persistence."""

from __future__ import annotations

import json
from pathlib import Path

from phys_agent.benchmark.report import generate_p2_figures, render_ablation_markdown, summarize_ablation_run
from phys_agent.harness.llm_client import ScriptedMockLLMClient
from phys_agent.harness.state_machine import PhysicsAgentHarness, extract_json_object
from phys_agent.harness.storage import AgentSQLiteStore
from phys_agent.solvers.heat_pde import solve_heat_diffusion


def test_extract_json_object_variants() -> None:
    assert extract_json_object('```json\n{"action": "final_answer", "value": 3.59}\n```')["value"] == 3.59
    assert extract_json_object('Thinking... {"action": "call_tool", "tool": "solve_tight_binding", "args": {"model": "ssh"}} done')["tool"] == "solve_tight_binding"
    assert extract_json_object("no json here") is None


def test_self_correction_loop_repairs_cfl_and_persists_sqlite(tmp_path: Path) -> None:
    ref = solve_heat_diffusion(
        0.01, 8.8e-5, 300.0, 300.0, 300.0, 500.0, 0.25, nx=201, dt_s=0.25 / 400.0, scheme="crank_nicolson", check_convergence=False
    )
    task = {
        "task_id": "ht_t2_01",
        "domain": "heat_pde",
        "tier": "trap_config",
        "prompt": "Solve 1D Si heating starting from explicit_ftcs nx=51 dt_s=0.005.",
        "unit": "K",
        "ground_truth": float(ref["t_center_k"]),
        "rel_tol": 0.02,
        "abs_tol": 1.0,
    }

    # Arm 0: Bare LLM guesses badly
    llm0 = ScriptedMockLLMClient([json.dumps({"action": "final_answer", "value": 395.0, "unit": "K"})])
    ep0, st0 = PhysicsAgentHarness(llm0).run_episode(task, arm="bare_llm")
    assert ep0["executable"] and not ep0["accuracy_passed"]

    # Arm 1: Single-shot copies unstable explicit_ftcs -> blows up, no retry!
    bad_call = json.dumps({
        "action": "call_tool",
        "tool": "solve_heat_diffusion",
        "args": {
            "length_m": 0.01, "alpha_m2_s": 8.8e-5, "t_left_k": 300.0, "t_right_k": 300.0,
            "t_init_k": 300.0, "source_k_per_s": 500.0, "t_end_s": 0.25,
            "nx": 51, "dt_s": 0.005, "scheme": "explicit_ftcs",
        },
    })
    llm1 = ScriptedMockLLMClient([bad_call, json.dumps({"action": "final_answer", "value": 300.0, "unit": "K"})])
    ep1, st1 = PhysicsAgentHarness(llm1).run_episode(task, arm="tool_single_shot")
    assert not ep1["verifier_passed"]
    assert "CFL_UNSTABLE" in ep1["initial_violation_codes"]

    # Arm 2: Verifier catches CFL_UNSTABLE -> LLM switches to crank_nicolson -> passes & recovers accuracy!
    good_call = json.dumps({
        "action": "call_tool",
        "tool": "solve_heat_diffusion",
        "args": {
            "length_m": 0.01, "alpha_m2_s": 8.8e-5, "t_left_k": 300.0, "t_right_k": 300.0,
            "t_init_k": 300.0, "source_k_per_s": 500.0, "t_end_s": 0.25,
            "nx": 81, "dt_s": 0.0025, "scheme": "crank_nicolson",
        },
    })
    final_ans = json.dumps({"action": "final_answer", "value": float(ref["t_center_k"]), "unit": "K"})
    llm2 = ScriptedMockLLMClient([bad_call, good_call, final_ans])
    ep2, st2 = PhysicsAgentHarness(llm2, max_retries=3).run_episode(task, arm="tool_verifier_loop")

    assert ep2["verifier_passed"]
    assert ep2["repaired_after_fail"]
    assert ep2["accuracy_passed"]
    assert ep2["n_retries"] == 1
    assert "CFL_UNSTABLE" in ep2["initial_violation_codes"]
    assert ep2["final_violation_codes"] == []

    # Verify SQLite persistence + resume + report/figure generation
    db = AgentSQLiteStore(tmp_path / "test.sqlite")
    db.register_run("r1", "mock-llm", {"max_retries": 3})
    db.save_episode("r1", ep0, st0)
    db.save_episode("r1", ep1, st1)
    ep2_id = db.save_episode("r1", ep2, st2)
    assert db.has_episode("r1", "ht_t2_01", "tool_verifier_loop")
    assert len(db.fetch_steps_for_episode(ep2_id)) == 3

    all_eps = db.fetch_episodes("r1")
    summary = summarize_ablation_run(all_eps, model_id="mock-llm")
    assert summary["arms"]["tool_verifier_loop"]["accuracy_pass_rate_pct"] == 100.0
    assert summary["violation_repair_breakdown"]["CFL_UNSTABLE"]["verifier_repaired"] == 1
    md = render_ablation_markdown(summary)
    assert "CFL_UNSTABLE" in md

    figs = generate_p2_figures(summary, all_eps, tmp_path / "figs")
    assert len(figs) == 4 and all(p.exists() for p in figs)
    db.close()
