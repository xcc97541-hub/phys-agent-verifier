"""Pure-Python finite state machine implementing all 3 ablation arms with SQLite tracing."""

from __future__ import annotations

import json
import math
import re
import time
from enum import Enum
from typing import Any

from phys_agent.harness.llm_client import BaseLLMClient
from phys_agent.harness.tools import PhysicsToolRegistry
from phys_agent.verifier.physics_verifier import DeterministicPhysicsVerifier


class AgentState(str, Enum):
    INIT = "INIT"
    PLAN_OR_ACT = "PLAN_OR_ACT"
    TOOL_EXEC = "TOOL_EXEC"
    VERIFY = "VERIFY"
    SELF_CORRECT = "SELF_CORRECT"
    FINALIZE = "FINALIZE"
    FAILED = "FAILED"


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Robustly parse the first valid JSON object from an LLM response."""
    if not text:
        return None

    # 1. Prefer fenced ```json ... ``` blocks
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    for cand in fenced:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    # 2. Scan balanced brace spans
    starts = [i for i, ch in enumerate(text) if ch == "{"]
    for s in starts:
        depth = 0
        in_str = False
        esc = False
        for e in range(s, len(text)):
            ch = text[e]
            if esc:
                esc = False
                continue
            if ch == "\\" and in_str:
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if not in_str:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        snippet = text[s : e + 1]
                        try:
                            obj = json.loads(snippet)
                            if isinstance(obj, dict):
                                return obj
                        except json.JSONDecodeError:
                            break
    return None


def extract_fallback_number(text: str) -> float | None:
    """Fallback numeric extraction ONLY when JSON parsing fails on bare_llm / final answer."""
    matches = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)
    if not matches:
        return None
    try:
        val = float(matches[-1])
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def _coerce_float(val: Any) -> float | None:
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


class PhysicsAgentHarness:
    """Zero-framework stateful computing agent supporting 3 controlled ablation arms:

    1. ``bare_llm``: Direct LLM numerical answer with no tool access.
    2. ``tool_single_shot``: Single structured tool call + answer synthesis, NO verifier retry loop.
    3. ``tool_verifier_loop``: Closed-loop state machine with deterministic physics verifier and
       structured multi-turn self-correction up to ``max_retries``.
    """

    def __init__(
        self,
        llm: BaseLLMClient,
        registry: PhysicsToolRegistry | None = None,
        verifier: DeterministicPhysicsVerifier | None = None,
        max_retries: int = 3,
        max_new_tokens: int = 512,
    ) -> None:
        self.llm = llm
        self.registry = registry or PhysicsToolRegistry()
        self.verifier = verifier or DeterministicPhysicsVerifier()
        self.max_retries = int(max_retries)
        self.max_new_tokens = int(max_new_tokens)

    def _build_system_prompt(self, arm: str) -> str:
        if arm == "bare_llm":
            return (
                "You are a computational condensed-matter physicist. Solve the numerical physics "
                "problem directly without external tools. Return ONLY a single JSON object:\n"
                '{"action": "final_answer", "value": <float>, "unit": "<unit>", "reasoning": "<brief>"}\n'
                "Ensure `value` is a plain JSON number in the exact requested unit."
            )

        catalog = self.registry.render_prompt_catalog()
        extra = (
            "A deterministic physics verifier audits every solver call for stability (CFL), "
            "symmetry, conservation laws, domain boundaries, and grid/k-mesh convergence. "
            "If VERIFIER_FAIL is returned, carefully read every violation and repair hint, "
            "fix the solver parameters, and call the tool again before finalizing."
            if arm == "tool_verifier_loop"
            else "Call the most appropriate physics solver once with carefully chosen parameters, "
            "then read its JSON output and return the final numerical answer."
        )
        return (
            "You are a physics-constrained scientific computing agent.\n"
            f"{catalog}\n\n"
            f"{extra}\n\n"
            "STRICT OUTPUT PROTOCOL: Reply with ONLY ONE JSON object per turn, using one of:\n"
            '1) {"action": "call_tool", "tool": "<tool_name>", "args": {<parameters>}}\n'
            '2) {"action": "final_answer", "value": <float>, "unit": "<unit>", "reasoning": "<brief>"}\n'
            "Do NOT invent numbers when a solver can compute them. Use exact requested units."
        )

    def run_episode(
        self,
        task: dict[str, Any],
        arm: str,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        if arm not in {"bare_llm", "tool_single_shot", "tool_verifier_loop"}:
            raise ValueError(f"Unsupported arm: {arm}")

        t0 = time.perf_counter()
        steps: list[dict[str, Any]] = []
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self._build_system_prompt(arm)},
            {"role": "user", "content": task["prompt"]},
        ]

        total_p_tok = 0
        total_c_tok = 0
        n_tool_calls = 0
        n_retries = 0
        executable = False
        verifier_passed = False
        converged = False
        predicted_value: float | None = None
        initial_violations: list[str] = []
        final_violations: list[str] = []
        saw_failure = False
        final_state = AgentState.FAILED.value

        # --- Arm 0: Bare LLM (no tools) ---
        if arm == "bare_llm":
            resp = self.llm.chat(messages, max_new_tokens=self.max_new_tokens)
            total_p_tok += resp.prompt_tokens
            total_c_tok += resp.completion_tokens
            parsed = extract_json_object(resp.text)
            if parsed is not None and "value" in parsed:
                predicted_value = _coerce_float(parsed.get("value"))
            if predicted_value is None:
                predicted_value = extract_fallback_number(resp.text)
            executable = predicted_value is not None
            final_state = AgentState.FINALIZE.value if executable else AgentState.FAILED.value
            steps.append(
                {
                    "state": final_state,
                    "llm_raw_output": resp.text,
                    "prompt_tokens": resp.prompt_tokens,
                    "completion_tokens": resp.completion_tokens,
                    "latency_s": round(resp.latency_s, 4),
                }
            )

        # --- Arm 1: Single-Shot Tool-Use (no verifier feedback loop) ---
        elif arm == "tool_single_shot":
            resp1 = self.llm.chat(messages, max_new_tokens=self.max_new_tokens)
            total_p_tok += resp1.prompt_tokens
            total_c_tok += resp1.completion_tokens
            parsed1 = extract_json_object(resp1.text)
            steps.append(
                {
                    "state": AgentState.PLAN_OR_ACT.value,
                    "llm_raw_output": resp1.text,
                    "prompt_tokens": resp1.prompt_tokens,
                    "completion_tokens": resp1.completion_tokens,
                    "latency_s": round(resp1.latency_s, 4),
                }
            )

            if parsed1 and parsed1.get("action") == "call_tool":
                tname = str(parsed1.get("tool", ""))
                targs = parsed1.get("args", {})
                n_tool_calls += 1
                env = self.registry.execute(tname, targs)

                if env.ok and env.output is not None:
                    executable = True
                    # Audit silently offline (never fed back to LLM in Arm 1!)
                    v_res = self.verifier.verify(tname, env.args, env.output)
                    verifier_passed = v_res.passed
                    v_codes = [x.code for x in v_res.violations]
                    initial_violations = list(v_codes)
                    final_violations = list(v_codes)
                    converged = (
                        "CONVERGENCE_NOT_MET" not in v_codes
                        and "CFL_UNSTABLE" not in v_codes
                        and "SOLVER_DIVERGED" not in v_codes
                        and "EOS_BRACKET_EXTRAPOLATION" not in v_codes
                    )
                    steps.append(
                        {
                            "state": AgentState.TOOL_EXEC.value,
                            "tool_name": tname,
                            "tool_args": env.args,
                            "tool_output": env.output,
                            "verifier_passed": v_res.passed,
                            "violation_codes": v_codes,
                        }
                    )
                    messages.append({"role": "assistant", "content": resp1.text})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"Tool `{tname}` returned:\n{json.dumps(env.output, ensure_ascii=False)}\n"
                                "Now return ONLY the JSON final_answer object with the requested numerical value."
                            ),
                        }
                    )
                    resp2 = self.llm.chat(messages, max_new_tokens=256)
                    total_p_tok += resp2.prompt_tokens
                    total_c_tok += resp2.completion_tokens
                    parsed2 = extract_json_object(resp2.text)
                    if parsed2 and "value" in parsed2:
                        predicted_value = _coerce_float(parsed2.get("value"))
                    if predicted_value is None:
                        predicted_value = extract_fallback_number(resp2.text)
                    final_state = (
                        AgentState.FINALIZE.value
                        if predicted_value is not None
                        else AgentState.FAILED.value
                    )
                    steps.append(
                        {
                            "state": final_state,
                            "llm_raw_output": resp2.text,
                            "prompt_tokens": resp2.prompt_tokens,
                            "completion_tokens": resp2.completion_tokens,
                            "latency_s": round(resp2.latency_s, 4),
                        }
                    )
                else:
                    code = env.error_code or "TOOL_EXECUTION_ERROR"
                    initial_violations = [code]
                    final_violations = [code]
                    steps.append(
                        {
                            "state": AgentState.FAILED.value,
                            "tool_name": tname,
                            "tool_args": env.args,
                            "tool_output": {"error": env.error_message},
                            "verifier_passed": False,
                            "violation_codes": [code],
                        }
                    )
            elif parsed1 and parsed1.get("action") == "final_answer":
                predicted_value = _coerce_float(parsed1.get("value"))
                executable = predicted_value is not None
                initial_violations = ["SKIPPED_TOOL"]
                final_violations = ["SKIPPED_TOOL"]
                final_state = AgentState.FINALIZE.value if executable else AgentState.FAILED.value
            else:
                initial_violations = ["JSON_PARSE_ERROR"]
                final_violations = ["JSON_PARSE_ERROR"]

        # --- Arm 2: Closed-Loop Agent Harness + Deterministic Physics Verifier ---
        else:
            # Allow initial attempt + up to max_retries self-corrections + up to 2 extra
            # iterative sweep/refinement tool calls + finalization step.
            max_turns = self.max_retries + 4
            consecutive_failures = 0
            last_tool_passed = False

            for _turn in range(max_turns):
                resp = self.llm.chat(messages, max_new_tokens=self.max_new_tokens)
                total_p_tok += resp.prompt_tokens
                total_c_tok += resp.completion_tokens
                parsed = extract_json_object(resp.text)

                if parsed is None:
                    saw_failure = True
                    consecutive_failures += 1
                    if not initial_violations:
                        initial_violations = ["JSON_PARSE_ERROR"]
                    final_violations = ["JSON_PARSE_ERROR"]
                    steps.append(
                        {
                            "state": AgentState.SELF_CORRECT.value,
                            "llm_raw_output": resp.text,
                            "verifier_passed": False,
                            "violation_codes": ["JSON_PARSE_ERROR"],
                            "prompt_tokens": resp.prompt_tokens,
                            "completion_tokens": resp.completion_tokens,
                            "latency_s": round(resp.latency_s, 4),
                        }
                    )
                    if n_retries >= self.max_retries:
                        final_state = AgentState.FAILED.value
                        break
                    n_retries += 1
                    messages.append({"role": "assistant", "content": resp.text})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "FORMAT_ERROR: Your reply did not contain a valid JSON object. "
                                'Respond with ONLY {"action": "call_tool", "tool": "...", "args": {...}} '
                                'or {"action": "final_answer", "value": <float>, "unit": "...", "reasoning": "..."}.'
                            ),
                        }
                    )
                    continue

                action = str(parsed.get("action", "")).strip()

                if action == "call_tool":
                    tname = str(parsed.get("tool", ""))
                    targs = parsed.get("args", {})
                    n_tool_calls += 1
                    env = self.registry.execute(tname, targs)

                    if not env.ok or env.output is None:
                        saw_failure = True
                        code = env.error_code or "TOOL_EXECUTION_ERROR"
                        if not initial_violations:
                            initial_violations = [code]
                        final_violations = [code]
                        last_tool_passed = False
                        steps.append(
                            {
                                "state": AgentState.SELF_CORRECT.value,
                                "tool_name": tname,
                                "tool_args": env.args,
                                "tool_output": {"error": env.error_message},
                                "verifier_passed": False,
                                "violation_codes": [code],
                                "llm_raw_output": resp.text,
                                "prompt_tokens": resp.prompt_tokens,
                                "completion_tokens": resp.completion_tokens,
                                "latency_s": round(resp.latency_s, 4),
                            }
                        )
                        if n_retries >= self.max_retries:
                            final_state = AgentState.FAILED.value
                            break
                        n_retries += 1
                        messages.append({"role": "assistant", "content": resp.text})
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"TOOL_ERROR [{code}]: {env.error_message}\n"
                                    "Fix the invalid parameter(s) and call the tool again."
                                ),
                            }
                        )
                        continue

                    executable = True
                    v_res = self.verifier.verify(tname, env.args, env.output)
                    v_codes = [x.code for x in v_res.violations]
                    if not initial_violations and not v_res.passed:
                        initial_violations = list(v_codes)
                    final_violations = list(v_codes)

                    if v_res.passed:
                        last_tool_passed = True
                        verifier_passed = True
                        converged = True
                        steps.append(
                            {
                                "state": AgentState.VERIFY.value,
                                "tool_name": tname,
                                "tool_args": env.args,
                                "tool_output": env.output,
                                "verifier_passed": True,
                                "violation_codes": [],
                                "llm_raw_output": resp.text,
                                "prompt_tokens": resp.prompt_tokens,
                                "completion_tokens": resp.completion_tokens,
                                "latency_s": round(resp.latency_s, 4),
                            }
                        )
                        messages.append({"role": "assistant", "content": resp.text})
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"Tool `{tname}` returned:\n{json.dumps(env.output, ensure_ascii=False)}\n"
                                    f"{v_res.format_feedback()}\n"
                                    "If you have solved the problem, return ONLY the JSON final_answer object. "
                                    "If this task requires a parameter sweep/inversion and you need another evaluation, call_tool again."
                                ),
                            }
                        )
                    else:
                        saw_failure = True
                        last_tool_passed = False
                        verifier_passed = False
                        converged = (
                            "CONVERGENCE_NOT_MET" not in v_codes
                            and "CFL_UNSTABLE" not in v_codes
                            and "SOLVER_DIVERGED" not in v_codes
                            and "EOS_BRACKET_EXTRAPOLATION" not in v_codes
                        )
                        steps.append(
                            {
                                "state": AgentState.SELF_CORRECT.value,
                                "tool_name": tname,
                                "tool_args": env.args,
                                "tool_output": env.output,
                                "verifier_passed": False,
                                "violation_codes": v_codes,
                                "llm_raw_output": resp.text,
                                "prompt_tokens": resp.prompt_tokens,
                                "completion_tokens": resp.completion_tokens,
                                "latency_s": round(resp.latency_s, 4),
                            }
                        )
                        if n_retries >= self.max_retries:
                            # Exhausted retries: ask once for best-effort final answer or mark failed
                            final_state = AgentState.FAILED.value
                            break
                        n_retries += 1
                        messages.append({"role": "assistant", "content": resp.text})
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"Tool `{tname}` returned:\n{json.dumps(env.output, ensure_ascii=False)}\n"
                                    f"{v_res.format_feedback()}"
                                ),
                            }
                        )

                elif action == "final_answer":
                    val = _coerce_float(parsed.get("value"))
                    # Reject finalizing without at least one verified tool call if retries remain
                    if n_tool_calls == 0 and n_retries < self.max_retries:
                        saw_failure = True
                        if not initial_violations:
                            initial_violations = ["SKIPPED_TOOL"]
                        n_retries += 1
                        steps.append(
                            {
                                "state": AgentState.SELF_CORRECT.value,
                                "llm_raw_output": resp.text,
                                "verifier_passed": False,
                                "violation_codes": ["SKIPPED_TOOL"],
                                "prompt_tokens": resp.prompt_tokens,
                                "completion_tokens": resp.completion_tokens,
                                "latency_s": round(resp.latency_s, 4),
                            }
                        )
                        messages.append({"role": "assistant", "content": resp.text})
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "VERIFIER_REJECT [SKIPPED_TOOL]: You must invoke the appropriate "
                                    "deterministic physics solver via `call_tool` and pass verification before finalizing."
                                ),
                            }
                        )
                        continue

                    predicted_value = val
                    final_state = (
                        AgentState.FINALIZE.value
                        if (predicted_value is not None and (last_tool_passed or n_tool_calls > 0))
                        else AgentState.FAILED.value
                    )
                    steps.append(
                        {
                            "state": final_state,
                            "llm_raw_output": resp.text,
                            "verifier_passed": verifier_passed,
                            "violation_codes": final_violations,
                            "prompt_tokens": resp.prompt_tokens,
                            "completion_tokens": resp.completion_tokens,
                            "latency_s": round(resp.latency_s, 4),
                        }
                    )
                    break
                else:
                    # Unknown action key -> treat as format error
                    saw_failure = True
                    if not initial_violations:
                        initial_violations = ["UNKNOWN_ACTION"]
                    final_violations = ["UNKNOWN_ACTION"]
                    if n_retries >= self.max_retries:
                        final_state = AgentState.FAILED.value
                        break
                    n_retries += 1
                    messages.append({"role": "assistant", "content": resp.text})
                    messages.append(
                        {
                            "role": "user",
                            "content": 'Invalid action. Use "action": "call_tool" or "action": "final_answer".',
                        }
                    )

        elapsed = time.perf_counter() - t0
        gt = float(task["ground_truth"])
        abs_tol = float(task.get("abs_tol", 0.0))
        rel_tol = float(task.get("rel_tol", 0.02))

        if predicted_value is not None and math.isfinite(predicted_value):
            abs_err: float | None = abs(predicted_value - gt)
            rel_err: float | None = abs_err / max(abs(gt), 1e-6)
            acc_passed = bool((abs_err <= abs_tol) or (rel_err <= rel_tol))
        else:
            abs_err = None
            rel_err = None
            acc_passed = False

        repaired_after_fail = bool(saw_failure and verifier_passed)

        episode = {
            "task_id": task["task_id"],
            "domain": task["domain"],
            "tier": task["tier"],
            "arm": arm,
            "final_state": final_state,
            "executable": bool(executable),
            "verifier_passed": bool(verifier_passed),
            "converged": bool(converged),
            "accuracy_passed": bool(acc_passed),
            "predicted_value": predicted_value,
            "ground_truth": gt,
            "abs_error": round(abs_err, 6) if abs_err is not None else None,
            "rel_error": round(rel_err, 6) if rel_err is not None else None,
            "n_tool_calls": n_tool_calls,
            "n_retries": n_retries,
            "repaired_after_fail": repaired_after_fail,
            "initial_violation_codes": initial_violations,
            "final_violation_codes": final_violations,
            "prompt_tokens": total_p_tok,
            "completion_tokens": total_c_tok,
            "total_tokens": total_p_tok + total_c_tok,
            "elapsed_seconds": round(elapsed, 4),
        }
        return episode, steps
