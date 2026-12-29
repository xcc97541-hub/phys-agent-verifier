# P2 简历 Bullet、核心可视化汇总与面试深挖题库 (`phys-agent-verifier`)

> **真实性声明**：本文档所有量化指标均来自 NVIDIA L4 (`22.03 GB` VRAM, `torch.bfloat16`) 实跑 `Qwen/Qwen2.5-7B-Instruct` 的 216 次完整评测日志（`72 tasks × 3 arms`，`2,701.5 s`），可由仓库 [`reports/metrics/p2_ablation_summary.json`](metrics/p2_ablation_summary.json) 与 [`reports/metrics/p2_all_episodes.json`](metrics/p2_all_episodes.json) 逐条复核。

---

## 一、可直接写入简历的 STAR 量化 Bullet（中文 + 英文）

### 中文版本（3 条，可直接按岗位微调）

1. **纯 Python 状态机与物理验证闭环架构**：针对通用大模型调用科学计算工具时易接受未收敛或数值发散解的问题，不依赖 LangChain/Dify 框架，基于纯 Python 独立构建 6 态有限状态机（`PLAN/EXECUTE/VERIFY/SELF_CORRECT/FINALIZE/FAILED`）与 SQLite 持久化追踪引擎，接入 2D 紧束缚能带、ASE 晶体状态方程（EOS）、1D 量子阱本征值与瞬态热扩散 PDE 4 类真实数值求解器，编写 14 条确定性物理检验规则（厄米性、时间反演对称、DOS 守恒、网格加密收敛、波函数边界泄漏、CFL 稳定判据与 EOS 凸性/括号检验）。
2. **云端 GPU 72 题三臂消融实验**：构造覆盖标准计算、参数陷阱（粗网格/边界截断/不稳定时间步/欠定拟合）与多步差分的三层 72 题回归基准，在 NVIDIA L4 GPU 上基于 `Qwen2.5-7B-Instruct`（BF16）完成 216 条完整轨迹消融评测；引入确定性物理 Verifier 闭环后，任务数值准确率由裸模型的 **13.9%**、单次工具调用的 **41.7%** 提升至 **75.0%**（相对单次工具调用 **+33.3 pp**、零回退），中位相对误差下降 **42 倍**（`4.793% -> 0.114%`），参数陷阱题准确率由 **33.3%** 跃升至 **87.5%**（**+54.2 pp**），初试失败自纠错修复率达 **89.5%（34/38）**。
3. **误差根因审计与成本-精度权衡分析**：基于 SQLite 全量轨迹日志对 18 条残余失败样例进行逐例拆解，发现 **77.8%（14/18）** 残余错误并非单步物理校验失效，而是 7B 模型多步规划提前终止（5 例）、跨步心算与上下文摘抄偏差（4 例）及 BCC/FCC 晶格初猜偏离导致的非线性 EOS 拟合失敛（3 例）；实测闭环方案仅增加 `1.84x` Token 消耗（`2,259 -> 4,165 tok/task`）即带来单位 Token 边际收益高于「裸模型 -> 单次工具调用」的精度跃升，并沉淀可复用工程改进方案。

### English Version (3 Quantitative STAR Bullets)

1. **Zero-Framework Physics Agent Harness & Deterministic Verifier**: Engineered a pure-Python 6-state finite-state machine (`PLAN -> EXECUTE -> VERIFY -> SELF_CORRECT -> FINALIZE/FAILED`) with SQLite trajectory persistence—without LangChain/Dify—orchestrating 4 real numerical physics solvers (2D tight-binding band structure, ASE EMT crystal EOS, 1D quantum-well eigensolver, and 1D transient heat PDE) gated by 14 deterministic physics checks (Hermiticity, time-reversal symmetry, DOS sum rule, mesh-refinement convergence, wavefunction boundary leakage, CFL stability, and EOS bracketing/convexity).
2. **Controlled 3-Arm GPU Ablation on 72-Task Regression Suite**: Constructed a 3-tier 72-task physics benchmark (standard, trap-configuration, and multi-step differential tasks) and ran a 216-episode BF16 ablation of `Qwen/Qwen2.5-7B-Instruct` on an NVIDIA L4 GPU; closing the loop with the deterministic physics verifier lifted numerical accuracy from **13.9%** (bare LLM) and **41.7%** (single-shot tool use) to **75.0%** (**+33.3 pp**, zero regressions), cut median relative error **42x** (`4.793% -> 0.114%`), boosted trap-config accuracy from **33.3%** to **87.5%** (**+54.2 pp**), and achieved an **89.5% (`34/38`)** autonomous self-correction repair rate.
3. **Forensic Failure Taxonomy & Token-Accuracy Pareto Audit**: Audited all 18 remaining loop-arm failures via persisted SQLite traces, isolating that **77.8% (`14/18`)** passed single-call physics verification yet failed from multi-step short-circuiting (`5`), post-solver mental arithmetic/copy errors (`4`), and unguided BCC-vs-FCC EOS initial guesses (`3`); demonstrated higher marginal accuracy-per-1k-tokens (`+17.5 pp/1k tok`) than adding unverified tool calls (`+13.9 pp/1k tok`).

---

## 二、一页可视化核心图表与答辩讲解索引

| 图表文件 | 核心看点（30 秒答辩话术） |
| :--- | :--- |
| [`fig01_ablation_headline.png`](figures/fig01_ablation_headline.png) | **主结果柱状图 + 分层拆解**：左图展示 Verifier 闭环把 Verifier Pass 从 `56% -> 94%`、数值准确率从 `42% -> 75%`；右图直击亮点——**Tier 2 参数陷阱题从 `33%` 拉升到 `88%`（+54 pp）**，证明确定性物理反馈而非 Prompt 技巧起决定作用。 |
| [`fig02_error_and_pareto.png`](figures/fig02_error_and_pareto.png) | **对数误差 ECDF + 精度/成本 Pareto 图**：左图清晰显示 Arm 2 曲线在 `10^-2% ~ 2%` 误差区间陡峭爬升（中位误差 `0.114%` vs Arm 1 `4.793%`）；右图量化延迟（`11.5s -> 19.1s`）与 Token 成本（`2.26k -> 4.17k`）的工程权衡。 |
| [`fig03_violation_repair_matrix.png`](figures/fig03_violation_repair_matrix.png) | **违规触发 vs 自纠错恢复矩阵**：`CFL_UNSTABLE`、`SOLVER_DIVERGED`、`BOUNDARY_LEAKAGE`、`UNBOUND_CONTINUUM_STATE`、`NORMALIZATION_VIOLATION` 均实现 **100% Verifier 修复**；同时坦诚暴露 `EOS_FIT_FAILED` 仅 `40%`（2/5）的真实短板。 |
| [`fig04_domain_arm_heatmap.png`](figures/fig04_domain_arm_heatmap.png) | **四物理领域 × 三实验臂热力图**：Tight-Binding（`88.9%`）与 Thermal PDE（`83.3%`）最稳健；Quantum Well 在 Verifier Pass 达 `100%` 的前提下精度仅 `55.6%`，直接引出 `BAD_CASE_ANALYSIS.md` 中多步 Stark 频移与心算退化的深度洞见。 |

---

## 三、面试官最可能连环追问的 10 个深挖题（基于真实代码答法）

### Q1. 为什么不用 LangChain / LangGraph / AutoGen，而要手写纯 Python 状态机？
- **基于真实代码的答法**：科学计算 Agent 最怕框架的黑盒重试吞掉中间数值状态或隐式改写提示词。在 `src/phys_agent/harness/state_machine.py` 中，我显式定义了 6 个状态（`PLAN`、`EXECUTE_TOOL`、`VERIFY`、`SELF_CORRECT`、`FINALIZE`、`FAILED`），并将**单次调用预算（`max_steps`）、连续纠错上限（`max_retries=3`）、Arm 开关（`enable_tools` / `enable_verifier`）与 JSON 协议解析**解耦为约 250 行零外部依赖的确定性代码。这样三个消融臂共享完全一致的底层模型与日志落盘，杜绝框架副作用污染消融结论，且单元测试（`tests/test_harness_and_sqlite.py`）用确定性 Mock 客户端 0.1 秒即可回归全部状态转移边界。

### Q2. 你的物理 Verifier 是如何避免「拿标准答案偷看作弊（Data Leakage）」的？
- **基于真实代码的答法**：`src/phys_agent/verifier/physics_verifier.py` 的输入**只有工具入参 `tool_args` 和求解器返回值 `tool_output`**，完全不知道任务 ID、题面文本或任何 `ground_truth`。所有 14 条规则都是物理第一性原理与数值分析的内在自洽判据：例如 Tight-Binding 检查哈密顿量厄米性、时间反演对称 $E(\mathbf{k}) = E(-\mathbf{k})$、态密度积分守恒及 `nk -> 2*nk` 网格加密差值；Quantum Well 检查波函数归一化与箱边界尾部概率密度 `max_boundary_leakage`；Thermal PDE 检查显式格式冯·诺依曼 CFL 数 $r = \alpha \Delta t / \Delta x^2 \le 0.5$ 与时间步细化收敛；Crystal EOS 检查体积极小值是否落在采样区间内部、体弹模量 $B_0 > 0$ 与拟合 RMS 残差。

### Q3. 既然 Verifier 能发现参数错误，为什么不直接写规则自动修参数，还要让 LLM 参与闭环？
- **基于真实代码的答法**：这是很好的系统边界问题。对于单一固定求解器，启发式自动调参（如固定把 `nk` 翻倍）确实更便宜；但真实科研与半导体仿真场景面临的是**自然语言问题 -> 多领域求解器选择 -> 参数映射 -> 跨条件多步差分/比值组合 -> 异常诊断决策**。例如热扩散显式格式触发 `CFL_UNSTABLE` 时，既可以缩小 `dt_s` 满足稳定性，也可以直接切换到无条件稳定的 `crank_nicolson` 隐式格式；实验日志证明 `Qwen2.5-7B` 收到诊断码后能结合物理语义做出策略切换（`CFL_UNSTABLE` 4/4 修复且准确率 4/4 恢复）。Verifier 负责**确定性守门与可解释诊断**，LLM 负责**跨工具语义编排与策略决策**。

### Q4. 为什么 Arm 2 在 `quantum_well` 上 Verifier Pass 达到 100%，但 Numerical Accuracy 只有 55.6%？
- **基于真实代码的答法**：这是本项目最有价值的真实发现（详见 `reports/BAD_CASE_ANALYSIS.md`）。拆解 Quantum Well 的 8 条失败轨迹：其中 **6 条全部在 Tier 3 多步题**，单步求解器全部通过物理校验，失败源于两类纯 Agent 认知缺陷——① **多步提前终止**（如 `qw_t3_01` / `qw_t3_06` 求 Stark 频移 $E_0(F)-E_0(0)$，模型只跑了加电场一次调用就误把 `delta_e10` 当频移交卷；`qw_t3_05` 把第一步被 Verifier 拒绝的错误值当成 400 meV 势垒结果）；② **验证后的心算/摘抄错**（如 `qw_t3_03` 两次调用分别算出 `23.20` 与 `7.49 meV`，真值比 `3.097` 误差仅 `0.68%`，但 7B 模型手算除法写成了 `8.32`）。另外 2 条是 `qw_t1_05`（已修出 `0.003%` 精度，但 JSON 里输出未转义 LaTeX `\hbar` 导致解析报错）和 `qw_t2_03`（双势阱隧穿劈裂对 `dx` 指数敏感，误差已从 `43.5%` 压到 `4.66%`）。

### Q5. 怎么看 `EOS_FIT_FAILED` 修复率只有 40%（2/5）？如果你做 v2 怎么彻底解决？
- **基于真实代码的答法**：查看 `p2_bad_cases.json` 中 3 条失败轨迹（`eos_t2_06`、`eos_t3_01`、`eos_t3_06`）发现高度一致的物理根因：对于 BCC Cu（真值 `2.86 Å`）和 BCC Al（真值 `3.21 Å`），7B 模型习惯性猜了 FCC 晶格常数（`3.6–4.05 Å`），忘了常规胞原子数从 4 变 2 时 $a_{\text{BCC}} \approx (2/4)^{1/3} a_{\text{FCC}} \approx 0.794\, a_{\text{FCC}}$。在 `+25%` 以上拉伸区，EMT 势能曲线进入非凸拐点外，`scipy.optimize.curve_fit` 直接失敛；而当前 Verifier 只返回 `EOS_FIT_FAILED` 却**没有告诉模型能量随晶格增大是在上升还是下降**。v2 只需在拟合失败时对已采样的 `(a_grid, E_grid)` 计算有限差分斜率 $\Delta E / \Delta a$，把方向梯度（如 `"dE/da > 0 across grid: decrease a_guess by 15–20%"`）注入诊断信息，就能把盲猜变成定向二分寻优。

### Q6. 为什么在 `tight_binding` 的 `tb_t3_02` 上即使把 `nk` 加到 `600` 依然报 `CONVERGENCE_NOT_MET`？
- **基于真实代码的答法**：这是凝聚态物理 k 网格采样的真实细节！`tb_t3_02` 是带 `strain_delta_t = 0.20` 单轴应变的无质量石墨烯（`delta = 0.0`），单轴应变会使狄拉克锥从高对称 $K$ 点发生动量偏移，不再落在均匀 Monkhorst-Pack `nk × nk` 网格的精确格点上，因此采样得到的有限网格带隙随 `nk`（`120 -> 360 -> 600`）呈现 `0.132 -> 0.020 -> 0.034 eV` 的非单调网格振荡。但题目实际要算的是总带宽 `bandwidth_ev`（已在 `nk=120` 收敛到 `17.280000 eV`）。这揭示了一个重要的 Verifier 设计教训：**收敛判据应当区分「全谱全局收敛」与「目标物理量收敛」，且对偏移狄拉克点应引入局部加密或四面体/自适应采样。**

### Q7. 你在 SQLite 里存了哪些表结构？为什么不用 JSON 文件直接落盘？
- **基于真实代码的答法**：`src/phys_agent/harness/storage.py` 设计了三张规范化表（`runs`、`episodes`、`steps`），开启 `WAL` 模式并按 `episode_id` 与 `step_idx` 建立外键索引。相比散落 JSON，SQLite 有三个直接工程优势：① **断点续跑与崩溃恢复**（云端 GPU 跑 216 轮耗时约 45 分钟，每完成一题立即事务提交）；② **结构化 SQL 聚合审计**（可按 domain/tier/violation_code/token 分布毫秒级下钻）；③ **完整轨迹回放**（每一步的 `llm_raw_output`、`tool_args_json`、`tool_output_json`、`violation_codes_json`、`prompt_tokens` 与 `latency_s` 全链路留痕，确保 `BAD_CASE_ANALYSIS.md` 每个案例都有原始证据）。

### Q8. 你的 72 题基准怎么保证「不是随手编造的简单题」，且 Ground Truth 绝对准确？
- **基于真实代码的答法**：在 `src/phys_agent/benchmark/tasks.py` 中，所有 72 题的 Ground Truth 均**不是手算近似值**，而是由超高分辨率参考求解器（Tight-Binding 用 `nk=240`、Quantum Well 用 `box_half_width >= 24 nm, n_grid=1200`、Heat PDE 用极细时间步 Crank-Nicolson、Crystal EOS 用精确居中晶格与 `15` 点 Birch-Murnaghan 拟合）在线确定性计算并经由 `scripts/01_verify_benchmark.py` 逐题反向过一遍 Verifier 确认 `passed == True` 后锁入 `benchmark_catalog.json`。72 题严格按 `4 物理领域 × 3 难度层 × 6 题` 均衡分布，避免某单一领域刷分。

### Q9. 本地模型部署与 GPU 推理上做了哪些工程细节来防止 OOM 或复现漂移？
- **基于真实代码的答法**：在 `src/phys_agent/harness/llm_client.py` 中做了三件事：① **显存自适应精度加载**：自动探测 CUDA 显存容量，在 `>= 19.5 GB` 显卡（如 NVIDIA L4 `22.03 GB` / A100）上启用原生 `torch.bfloat16`，在 `15 GB` T4 上自动降级为 `bitsandbytes` 4-bit NF4 量化（我们在 Colab 初次分配到 T4 时真实踩过 15.2 GB BF16 OOM 坑，据此补齐了自适应加载并在最终实测切回 L4 原生 BF16）；② **严格确定性解码**：全程 `do_sample=False`（greedy decoding）并固定随机种子，确保同硬件同权重下结果可复现；③ **原生 Token 精确计量**：直接基于 `tokenizer` 的 `input_ids` 与新生成序列长度累计 `prompt_tokens` / `completion_tokens`，不做字符数估算。

### Q10. 如果要把这套系统迁移到半导体制造（如 TCAD 仿真、ATE 测试程序调试或良率根因 Agent），哪些模块可直接复用？
- **基于真实代码的答法**：核心骨架（FSM 状态机、类型化工具分发、SQLite 全链路审计、结构化违规码 -> 自纠错反馈契约）是领域无关的，100% 可直接复用。迁移到半导体工程只需替换 `solvers/` 与 `verifier/` 两层：
  - **TCAD / 器件仿真**：Verifier 检查泊松-连续性方程牛顿迭代残差、网格长宽比、接触边界电流守恒（$\sum I_k = 0$）与物理边界单调性；
  - **ATE 测试 / 良率分析 Agent**：Verifier 校验 SQL 查询是否存在样本量不足、lot 泄漏、单位量纲错误或缺失基线对照，一旦不满足即打回重写查询，避免 Agent 对产线输出「看似合理实则带偏的假根因」。
