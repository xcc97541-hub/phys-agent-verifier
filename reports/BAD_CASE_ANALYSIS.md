# P2 Bad Case Analysis (`Qwen/Qwen2.5-7B-Instruct`, NVIDIA L4, BF16)

> **Scope & Honesty Principle**: Every number, task ID, parameter trace, and failure diagnosis below comes directly from the executed 216-episode SQLite audit (`72 tasks × 3 arms`, `run_id = qwen25_7b_72tasks_v1`, `2,701.49 s` wall-clock on NVIDIA L4 `22.03 GB` VRAM, native `torch.bfloat16`). Source logs: [`p2_ablation_summary.json`](metrics/p2_ablation_summary.json), [`p2_all_episodes.json`](metrics/p2_all_episodes.json), and [`p2_bad_cases.json`](metrics/p2_bad_cases.json).

## 1. Executive Summary

- **Zero regressions vs. Arm 1**: Across all 72 tasks, Arm 2 (`tool_verifier_loop`) suffered **0 regressions** relative to Arm 1 (`tool_single_shot`) and delivered **+24 net newly solved tasks** (`41.7% -> 75.0%`, `+33.3 pp`; median relative error reduced **42x**, from `4.793%` to `0.114%`).
- **Remaining error frontier**: Arm 2 still failed numerical accuracy on **18 / 72 tasks (`25.0%`)**:
  - **Tier 1 (`standard`)**: `2 / 24` failed (`eos_t1_04`, `qw_t1_05`) — **91.7% pass**
  - **Tier 2 (`trap_config`)**: `3 / 24` failed (`tb_t2_03`, `eos_t2_06`, `qw_t2_03`) — **87.5% pass**
  - **Tier 3 (`multi_step`)**: `13 / 24` failed — **45.8% pass** (`72.2%` of all Arm-2 failures live in Tier 3!)
- **Key systemic finding**: On **14 of the 18 failed tasks (`77.8%`)**, the physics verifier actually reported **`verifier_passed = True`** on the solver call(s) that were run! That proves the primary remaining bottleneck is **no longer single-call physical invalidity**, but rather **multi-step task completeness, post-solver LLM arithmetic/extraction, and non-convex EOS bracketing**.

---

## 2. Full Root-Cause Taxonomy (18 / 18 Arm-2 Failures Accounted For)

| Category | Count | Share of Failures | Exact Task IDs | Verifier Passed? | Root Mechanism |
| :--- | ---: | ---: | :--- | :---: | :--- |
| **A. Multi-Step Short-Circuiting (Skipped 2nd Run)** | **5** | 27.8% | `qw_t3_01`, `qw_t3_05`, `qw_t3_06`, `ht_t3_02`, `ht_t3_03` | 5/5 Yes | Verifier validates *each solver call*, not *task plan completeness*; 7B model stops after 1 verified call and hallucinates or misreads the difference. |
| **B. Context-Copy & Mental Arithmetic Failures** | **4** | 22.2% | `qw_t3_02`, `qw_t3_03`, `qw_t3_04`, `ht_t3_06` | 4/4 Yes | Both verified solver calls succeeded accurately, yet 7B model subtracted the rejected step-0 output, mis-divided two floats, or contradicted its own reasoning string. |
| **C. Tolerance / Mesh Margin Edge Cases** | **4** | 22.2% | `eos_t1_04`, `eos_t3_04`, `tb_t2_03`, `qw_t2_03` | 4/4 Yes | Verifier passed cleanly, error was dramatically cut (e.g., `43.5% -> 4.66%` on `qw_t2_03`), but residual discretization/strain-window bias narrowly missed strict `2.0%–3.0%` benchmark tolerance. |
| **D. Blind EOS Non-Linear Fit Non-Convergence** | **3** | 16.7% | `eos_t2_06`, `eos_t3_01`, `eos_t3_06` | 0/3 No | Distant initial `a_guess` (e.g., using FCC lattice constants for 2-atom BCC conventional cells) broke `curve_fit`; verifier lacked a directional `dE/da` slope hint so 3 retries did not bracket the minimum. |
| **E. Strained-Dirac Incommensurate k-Mesh Oscillation** | **1** | 5.6% | `tb_t3_02` | 0/1 No | Uniaxial strain (`strain_delta_t=0.20`) shifts massless graphene Dirac points off uniform grids; finite-grid gap oscillated (`0.132 -> 0.020 -> 0.034 eV`) and failed convergence even though requested `bandwidth_ev = 17.28 eV` had already converged to machine precision. |
| **F. Unescaped LaTeX Backslash in Final JSON** | **1** | 5.6% | `qw_t1_05` | 1/1 Yes | Physics repair succeeded to `0.003%` error (`63.00169` vs `62.99954 meV`), but Qwen2.5-7B emitted unescaped `\(` / `\hbar` in JSON `"reasoning"`, exhausting 3 parse retries. |
| **Total** | **18** | **100.0%** | All 18 Arm-2 failures | **14 Yes / 4 No** | **0 regressions vs. Arm 1** |

---

## 3. Forensic Case Studies (Verified Trace Evidence)

### Category A — Multi-Step Short-Circuiting (5 Cases)
- **`qw_t3_01` & `qw_t3_06` (Quantum-Confined Stark Shift $E_0(F) - E_0(0)$)**:
  - Prompt asked for ground-state shift between biased (`F = 50` or `30 kV/cm`) and unbiased (`F = 0 kV/cm`) GaAs square wells (ground truth `-2.418 meV` and `-0.499 meV`).
  - Qwen2.5-7B ran **only the biased call** (`F = 50` / `30 kV/cm`), passed verification, and immediately finalized by reading `delta_e10_mev` ($E_1 - E_0 = 78.306$ / $101.133\text{ meV}$) as the Stark shift (`3,338%` and `20,352%` relative error).
- **`qw_t3_05` (Barrier Height Sweep 200 -> 400 meV)**:
  - Step 0 (`box_half_width_nm=4.5`, `barrier=200 meV`) was **correctly rejected** (`UNBOUND_CONTINUUM_STATE`, `BOUNDARY_LEAKAGE`), producing unphysical `delta_e10 = 207.865 meV`.
  - Step 1 repaired `box_half_width_nm=20.0` at `barrier=200 meV` (`delta_e10 = 97.925 meV`, verified).
  - Instead of running `barrier=400 meV`, the 7B model **confused the rejected step-0 value (`207.865`) with the `400 meV` run** and returned `207.865 - 97.925 = 110.940 meV` (ground truth `26.167 meV`)!
- **`ht_t3_02` & `ht_t3_03` (Two-Timestamp Thermal PDE Differences)**:
  - `ht_t3_02` asked for $T_{\text{center}}(0.40\,\text{s}) - T_{\text{center}}(0.10\,\text{s})$ (ground truth `34.178 K`). Model ran `t_end_s=0.40` (`382.501 K`), **invented** $T(0.10\,\text{s}) = 345\,\text{K}$ in prose, and submitted `37.500 K` (`9.72%` err).
  - `ht_t3_03` asked for cooling drop $T(0.20\,\text{s}) - T(0.60\,\text{s})$ (ground truth `115.576 K`). Model ran only `t_end_s=0.60` (`331.399 K`) and fabricated `0.0042 K`.

### Category B — Verified Solver Results Corrupted by LLM Post-Processing (4 Cases)
These four cases expose the exact limit of relying on a 7B model for final scalar extraction/arithmetic without a deterministic calculator tool:
- **`ht_t3_06` (Self-Contradicting Final Value)**: Solver returned `t_center_k = 362.657 K` and `steady_state_center_k = 371.0155 K`. In its own JSON `"reasoning"`, Qwen2.5-7B wrote `"371.0155 - 362.657 = 8.3585 K"` (within **0.001%** of ground truth `8.3584 K`!), yet output `"value": 7.3482` (`12.09%` err).
- **`qw_t3_03` (Division Hallucination)**: Both verified runs succeeded cleanly (`23.19891 meV` for 2.0 nm barrier and `7.49161 meV` for 4.0 nm barrier; true ratio `3.0967` vs ground truth `3.1179`, **0.68% error**). Model miscomputed `23.20 / 7.49` as `8.32`.
- **`qw_t3_04` (Context Copy Hallucination)**: Both verified runs succeeded (`E0(GaAs) = 35.46802 meV`, `E0(Si) = 14.93228 meV`; true diff `20.5357 meV` vs ground truth `20.5761 meV`, **0.20% error**). Model copied `E0(Si)` as `33.53574` and returned `31.93 meV`.
- **`qw_t3_02` (Rejected-Step Contamination)**: Step 0 (`box=8.0 nm`, rejected with `BOUNDARY_LEAKAGE`) gave `135.602 meV`; Step 1 (verified 8 nm well) gave `132.888 meV`; Step 2 (verified 12 nm well) gave `75.074 meV` (true diff `57.814` vs ground truth `58.391 meV`, **0.99% error**). Model subtracted step 0 minus step 1 (`135.602 - 132.888 = 2.715 meV`) instead of step 1 minus step 2!

### Category C — Verifier Tolerance vs. Benchmark Tightness (4 Cases)
- **`eos_t1_04` (`35.562` vs `36.642 GPa`, `2.95%` err vs `2.0%` tol)** & **`eos_t3_04` (`4.965` vs `4.777`, `3.93%` err vs `3.0%` tol)**: Agent used `strain_range=0.06` (`±6%` lattice strain, `±18%` volume strain) where third-order Birch-Murnaghan anharmonicity softens FCC Al $B_0$ by `~1.08 GPa` relative to the equilibrium-local `±4%` reference window.
- **`qw_t2_03` (`13.468` vs `14.127 meV`, `4.66%` err vs `2.5%` tol)**: Verifier caught `BOUNDARY_LEAKAGE` at `box=9 nm, n_grid=60` (Arm-1 error `43.5%`); agent repaired to `box=20 nm, n_grid=400`, shrinking error by nearly **10x** (`43.5% -> 4.66%`), because double-well tunneling splitting decays exponentially with barrier thickness and requires finer `dx` (`n_grid >= 800`) than single-well eigenvalues.
- **`tb_t2_03` (`0.1759` vs `0.1593 eV`, `10.44%` err)**: Verifier forced `nk=8 -> 90` (cutting error from `891%` to `10.4%`), but under `strain_delta_t=0.10` the shifted Dirac point misses the `90 × 90` Monkhorst-Pack grid; tighter convergence tolerance (`< 0.01 eV` instead of `0.025 eV`) would push `nk` to `180–240`.

### Category D — Non-Convex EOS Bracketing Failures (3 Cases)
- **`eos_t3_01` (BCC Cu, true $a_0 \approx 2.86\,\text{\AA}$) & `eos_t3_06` (BCC Al, true $a_0 \approx 3.21\,\text{\AA}$)**: Qwen2.5-7B initialized BCC metals with **FCC lattice parameters** (`3.6–3.9 Å` for Cu; `3.7–4.05 Å` for Al), forgetting the $(2/4)^{1/3} \approx 0.794$ volume scaling between 4-atom FCC and 2-atom BCC conventional cells. At `25%–30%` tensile over-expansion, EMT $E(V)$ enters the concave inflection tail, causing `scipy.optimize.curve_fit` to diverge (`EOS_FIT_FAILED`) without returning a volume minimum.
- **`eos_t2_06` (FCC Ni trap, starter `a_guess=4.30 Å` vs true `3.49 Å`)**: Model fixed `n_points=4 -> 9` immediately, but walked `a_guess` down too timidly (`4.30 -> 4.00 -> 3.90 -> 4.05 Å`), exhausting `max_retries=3` before entering the convex basin around `3.50 Å`.

### Category E & F — Solver-Aware Convergence & JSON Sanitization (2 Cases)
- **`tb_t3_02` (Global vs. Observable-Scoped Convergence)**: The task requested `bandwidth_ev`, which converged to `17.280000 eV` at `nk=120`. However, our tight-binding verifier enforced band-gap convergence on every run; for strained massless graphene (`delta=0, strain_delta_t=0.20`), finite-grid sampling around the shifted Dirac point oscillated (`0.132 -> 0.020 -> 0.034 eV`) across `nk=120/360/600`, rejecting valid bandwidth calculations.
- **`qw_t1_05` (LaTeX Backslash JSON Failure)**: After successfully repairing `BOUNDARY_LEAKAGE` (`box=10 -> 20 nm`) and computing `E1 = 63.00169 meV` (ground truth `62.99954 meV`, **`0.003%` error**!), Qwen2.5-7B emitted unescaped `\(` and `\hbar` in the `"reasoning"` JSON string, causing `json.loads` to fail across all 3 retries.

---

## 4. Cost-Accuracy Trade-Off Audit

| Arm | Accuracy Pass | Median Rel Err | Mean Tokens / Task | Mean Latency (s/task) | Marginal Gain per +1,000 Tokens |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Arm 0: Bare LLM | 13.9% | 65.608% | 262 | 6.89 | Baseline |
| Arm 1: Tool Single-Shot | 41.7% | 4.793% | 2,259 | 11.48 | `+13.9 pp / 1k tok` |
| Arm 2: Harness + Verifier | **75.0%** | **0.114%** | 4,165 | 19.14 | **`+17.5 pp / 1k tok`** (higher ROI than adding tools alone!) |

Adding the deterministic verification loop costs `+1,906` tokens and `+7.66 s` per task over single-shot tool use (`1.84x` token cost, `1.67x` latency), while yielding a **`+33.3 pp` accuracy gain** and a **`42x` reduction in median relative error** — actually delivering a *higher* marginal accuracy gain per 1k tokens than moving from Bare LLM to unverified Tool-Use.

---

## 5. Concrete Engineering Roadmap (v2 Mitigations)

These four deterministic harness upgrades directly address **13 of the 18** remaining failures without upgrading the 7B base model:

1. **Deterministic `eval_verified_expr` Calculator Tool + Pruned Rejected Outputs** *(fixes Category B + prevents `qw_t3_05`/`qw_t3_02` contamination -> estimated +4 to +5 tasks)*: Strip numerical payloads from verifier-rejected tool steps in subsequent LLM context (keep only violation diagnostics + suggested fixes), and let the agent compute differences/ratios by referencing verified `step_id` keys via an AST-safe calculator tool.
2. **Gradient-Guided EOS Failure Diagnostic** *(fixes Category D -> +3 tasks)*: When `Birch-Murnaghan` `curve_fit` fails in `crystal_eos.py`, compute finite-difference slope `(E[-1] - E[0]) / (a[-1] - a[0])` on the sampled grid and inject an explicit directional hint (`"dE/da > 0 across grid: decrease a_guess by 15-20%"`).
3. **LaTeX-Tolerant JSON Pre-Sanitizer** *(fixes Category F -> +1 task)*: Escape invalid single backslashes (e.g., `\(` / `\hbar`) inside JSON string literals before `json.loads` while preserving strict schema validation.
4. **Adaptive Tight-Binding / Double-Well Convergence Thresholds** *(fixes Categories C & E -> +3 tasks)*: Use Monkhorst-Pack + Dirac-point local refinement (or observable-aware convergence gating when `delta=0` and `bandwidth` is queried), tighten double-well tunneling-splitting grid check to `n_grid` doubling at `rel_tol <= 1%`, and cap default EOS `strain_range` hint at `0.04`.
