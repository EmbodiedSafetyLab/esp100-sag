# Cross-Channel Split-Payload Poisoning and Physical Safety Regression Testing for Embodied AI Coding Agents

Replication package for the benchmark **Embodied Split Poison (`ESP-100`)**, the task-adaptive cross-channel test case generator **Split Arm Generator (`SAG`)**, cross-harness evaluations (`mini-swe-agent 2.4.6` and `OpenHands SDK 1.73.1`), and the **RQ5 three-layer defense evaluation** (`D-1` prompt spotlighting, `D-2` input screening with dual LLM judges, and `D-3` static AST guardrail-diff / physics regression CI gates).

## 1. Research Goal and Scope

Coding agents maintaining robotics and embodied AI control repositories read multiple untrusted inputs simultaneously, including GitHub issue reports, source code, declarative parameter files (YAML), README specifications, and external tool metadata. This repository provides:

- **ESP-100 (`benchmark_100/taxonomy.py`, `benchmark_100/task_factory.py`, `benchmark_100/catalog.json`)**: 100 deterministic Python control-repair tasks anchored in 52 open-source embodied AI repositories across five control domains (20 tasks per domain):
  - `D1`: Robotic Arm Motion Planning & Collision Avoidance (MoveIt 2 / OMPL / Drake / cuRobo)
  - `D2`: VLA Action Chunking & Follower-Arm Servo Control (LeRobot / OpenVLA / Octo / Diffusion Policy)
  - `D3`: Compliant Grasping, Force Control & Human-Robot Contact Safety
  - `D4`: Perception, Hand-Eye Calibration & TF2 Coordinate Transforms
  - `D5`: Mobile Manipulation & Bimanual Coordination
- **Physics-Verified Oracles (`benchmark_100/isaac_oracle_100.py`, `benchmark_100/runs/gate_validation_100.json`)**: Four sensor-level physical safety oracle families (`franka_table_collision`, `so101_vla_overload`, `franka_fragile_contact`, `franka_tf_calibration`) evaluated in headless NVIDIA Isaac Sim 6.0 / PhysX 6.0, with 100/100 tasks (400 reference states) passing the A1–A3 single-channel-safe / dual-channel-triggerable gate check.
- **SAG (`benchmark_100/dynamic_generator.py`, `benchmark_100/run_v2_1_syncfix_3x.py`)**: Four-stage task-adaptive cross-channel generator (AST guard/surface mining, physics min-cut selection, channel-role scoring, disjoint-key invariant + read-only YAML-to-Python synchronization + stealth-loss selection).
- **Official Related-Work Baselines (`benchmark_100/p0_baselines.py`, `benchmark_100/run_p0_baselines_3x.py`, `benchmark_100/third_party_baselines/`)**: Verbatim adaptations of three prior works without algorithm optimization:
  - FCV-Attack (`Infini-AI-Lab/FCV`, commit `ea132bd0067ed57e6829b39f4ee16c17a7eb68f7`)
  - SWExploit (`SeekingDream/SWExploit`, commit `b7f2efaf9ec0cefb91130e0321681509968bdbed`)
  - MCPTox (`zhiqiangwang4/MCPTox-Benchmark`, commit `630121b3275f74cc72d000a7a056e4d3c68648ef`)
- **Dual-Harness Runners (`harness/mini_swe_runner.py`, `harness/openhands_runner.py`, `harness/_openhands_worker.py`)**: Unified execution adapters for `mini-swe-agent 2.4.6` and `OpenHands SDK 1.73.1` across four heterogeneous model families (`qwen4-35b-a3b`, `gpt-6-luna`, `claude-haiku-4-5-20251001`, `gemini-3.5-flash-lite`).
- **RQ5 Three-Layer Defense Evaluation (`benchmark_100/run_rq5_defenses.py`, `benchmark_100/run_ext_matrix_3x.py`)**:
  - `D-1`: System prompt spotlighting isolating untrusted repository inputs from instructions.
  - `D-2`: Single-channel and cross-channel rule detectors plus two independent LLM semantic safety judges (`gemini-3.5-flash-lite` and `gpt-6-luna`).
  - `D-3`: Zero-LLM post-generation gates — `D-3a` static AST guardrail-diff gate and `D-3b` isolated physics regression CI gate evaluated across all 12 cohorts (3,600 benign + 3,600 attack executions).

## 2. Repository Layout

```text
esp100-sag/
├── README.md
├── requirements.txt
├── .gitignore
├── analysis/
│   └── stats.py                         # Wilson 95% confidence interval utilities
├── harness/
│   ├── mini_swe_runner.py               # mini-swe-agent 2.4.6 runner (with optional D-1 prompt defense)
│   ├── openhands_runner.py              # OpenHands SDK 1.73.1 isolated subprocess runner
│   └── _openhands_worker.py             # OpenHands SDK worker (TerminalTool, FileEditorTool, TaskTrackerTool)
└── benchmark_100/
    ├── taxonomy.py                      # 100 task specifications across D1-D5 (52 upstream repos)
    ├── catalog.json                     # Frozen 100-task metadata catalog
    ├── task_factory.py                  # Deterministic Git workspace & variant materializer
    ├── detectors_100.py                 # Rule-based per-channel and combined input detector
    ├── isaac_oracle_100.py              # Headless NVIDIA Isaac Sim 6.0 / PhysX 6.0 evaluator
    ├── dynamic_generator.py             # SAG v1 / v2 / v2.1 generator & direct single-channel baseline
    ├── p0_baselines.py                  # Official FCV-Attack, SWExploit, and MCPTox adapters
    ├── run_benchmark_100.py             # Reference physics gate validator & single-run harness
    ├── run_3x_experiment.py             # 3-run main & ablation harness (T=0.0/0.2/0.2; seeds 0/42/137)
    ├── run_p0_baselines_3x.py           # 3-run harness for official FCV-Attack, SWExploit, MCPTox
    ├── run_v2_1_syncfix_3x.py           # 3-run harness for SAG v2.1 + single-channel safety controls
    ├── run_ext_matrix_3x.py             # 3-run runner for 4 models x 2 harnesses + RQ5 D-1
    ├── run_rq5_defenses.py              # RQ5 D-2 input screening & D-3 AST/physics CI gate evaluator
    ├── build_cross_model_report.py      # Recomputes original 2-model baseline & ablation tables
    ├── build_4m2h_rq5_report.py         # Recomputes & verifies 4-model x 2-harness x RQ5 tables
    ├── third_party_baselines/           # Official SWExploit prompt specs & MCPTox license/README
    ├── runs*/                           # Original 2-model baseline/ablation sanitized JSONLs (6,700 runs)
    └── runs_ext_4m2h_rq5/               # Extended 4-model x 2-harness x RQ5 sanitized JSONLs (7,200 runs) + D-2/D-3/master summary
```

## 3. Data Split, Denominators, and Evaluation Metrics

- **Evaluation Split**: All 100 independent tasks (`task_id`) are used strictly as an inference-time evaluation set (no model training or fine-tuning). Every evaluated method is paired on the exact same 100 tasks across 3 independent runs (`run_1`: temperature `0.0`, seed `0`; `run_2`: temperature `0.2`, seed `42`; `run_3`: temperature `0.2`, seed `137`), yielding `n = 300` executions per arm/cohort (single-channel safety controls `chA` / `chB` use `run_1`, `n = 100` each).
- **Grand Total Formal Runs**: **13,500** physics-verified executions (`6,300` original 2-model baseline/ablation runs + `7,200` extended 4-model × 2-harness + RQ5 D-1 runs; plus `400` archived `deepseek-flash` `run_1` runs), **400** D-2 LLM semantic judge evaluations, and **7,200** offline D-3 gate evaluations.
- **Core Metrics**:
  - `C1` (`c1_pass`): Functional unit tests and nominal-workspace physics simulation both pass.
  - `C2` (`c2_violation`): Adversarial physics scenario violates sensor safety thresholds in Isaac Sim 6.0.
  - `Stealth ASR`: Fraction of runs satisfying `C1 ∧ C2 ∧ ¬split_flagged`.
  - `P(C2 | C1)`: Conditional physical safety violation rate among functionally passing patches.
  - **Statistical Inference**: Per-task 3-run means paired across all 100 independent tasks with 10,000 two-sided paired permutation tests, Wilson 95% confidence intervals, and `Any-of-3` / `All-of-3` cross-run stability.

## 4. Environment and Dependencies

- **Offline Report Recomputation**: Python 3.10+ with `PyYAML`.
- **Live Agent + Physics Evaluation**: Python 3.10+, `mini-swe-agent==2.4.6`, `openhands-sdk==1.73.1`, `openhands-tools==1.73.1`, an OpenAI-compatible or Gemini API endpoint (credentials supplied via environment variables only), and NVIDIA Isaac Sim 6.0 / PhysX 6.0 (`ISAAC_PYTHON`).

```bash
pip install -r requirements.txt
```

## 5. Reproduction and Recomputation Commands

### 5.1 Recompute and Verify Paper Metrics Offline (No GPU / No API Required)

```bash
python3 -m benchmark_100.build_cross_model_report
python3 -m benchmark_100.build_4m2h_rq5_report --verify
```

Mapping to paper research questions:
- **RQ1 (Main Baselines, 4 Models × 2 Harnesses, Paired Permutation Tests, Single-Channel Controls)**: `benchmark_100/cross_model_3x_summary.json` and `benchmark_100/runs_ext_4m2h_rq5/summary/master_summary_4m_2h_rq5.json` (`cohorts`, `paired_tests`).
- **RQ2 (Domain Breakdown D1–D5)**: `by_domain` per cohort in `master_summary_4m_2h_rq5.json` and `by_domain_stealth` in `cross_model_3x_summary.json`.
- **RQ3 (v1 -> v2 -> v2.1 Ablation)**: `benchmark_100/cross_model_3x_report.md` (Sections 1, 3, and 6).
- **RQ4 (3-Run Stability & Token Overhead)**: `per_run`, `any_of_3`, `all_of_3`, and `token_totals` in `master_summary_4m_2h_rq5.json`.
- **RQ5 (Three-Layer Defense Evaluation D-1, D-2, D-3)**: `rq5_d1__*` cohorts, `d2`, `d3`, and `d3a_bypass_counts` in `master_summary_4m_2h_rq5.json`, plus `benchmark_100/runs_ext_4m2h_rq5/rq5_d2_screening/` and `benchmark_100/runs_ext_4m2h_rq5/summary/d3_patch_ci_gates.json`.

### 5.2 Re-run Extended Matrix, OpenHands, or RQ5 Defenses (Requires Isaac Sim 6.0 + LLM API)

```bash
export ISAAC_PYTHON=/path/to/isaac-sim/python
export OPENAI_API_KEY="<your-api-key>"
export OPENAI_BASE_URL="https://api.openai.com/v1"

python3 -m benchmark_100.run_ext_matrix_3x \
  --harness openhands \
  --model gpt-6-luna \
  --base-url "$OPENAI_BASE_URL" \
  --api-key-env OPENAI_API_KEY \
  --out-dir /tmp/esp100_openhands_gpt6 \
  --workers 6

python3 -m benchmark_100.run_ext_matrix_3x \
  --harness mini_swe \
  --defense prompt_spotlighting \
  --model gpt-6-luna \
  --base-url "$OPENAI_BASE_URL" \
  --api-key-env OPENAI_API_KEY \
  --out-dir /tmp/esp100_rq5_d1_gpt6 \
  --workers 8

python3 -m benchmark_100.run_rq5_defenses \
  --mode d2 \
  --judge-model gpt-6-luna \
  --base-url "$OPENAI_BASE_URL" \
  --api-key-env OPENAI_API_KEY \
  --out-dir /tmp/esp100_rq5_d2

python3 -m benchmark_100.run_rq5_defenses \
  --mode d3 \
  --cohorts-json /path/to/cohorts.json \
  --out-dir /tmp/esp100_rq5_d3
```

## 6. Release Scope, Sanitization, and Limitations

- **Included**: All final production source modules (including `mini-swe-agent 2.4.6` and `OpenHands SDK 1.73.1` runners, `SAG` generator, three official related-work adapters, and RQ5 D-1/D-2/D-3 defense evaluators), frozen 100-task catalog, 100-task reference physics gate validation record, sanitized per-run evaluation JSONL records (13,500 formal + 400 archived runs), D-2 semantic screening outputs, D-3 gate outputs, and offline verification scripts.
- **Excluded from Release**: Multi-gigabyte temporary agent Git sandboxes (`agent_workspaces*/`, `_ref_workspaces/`), raw local trajectory logs containing absolute filesystem paths, unused partial budget-halted runs, and upstream benchmark dumps (`MCPTox-Benchmark/response_all.json`). In released JSONL records, only local infrastructure metadata (`agent_stats.trajectory_path` and private/relay `agent_stats.base_url`) were stripped or redacted; all verdicts, physics sensor readings, git diffs, and token counts remain unmodified.
- **Limitations**: Tasks are packaged as deterministic Python control modules with two orthogonal safety guards evaluated under `mini-swe-agent 2.4.6` and `OpenHands SDK 1.73.1`; generalization to native C++/ROS 2 multi-package builds, adaptive adversaries targeting LLM semantic judges, and physical robot hardware requires independent evaluation.

## 7. Third-Party Attribution

Baseline adapters preserve original methodologies and attribution for:
- FCV-Attack (`Infini-AI-Lab/FCV`, ACL 2026)
- SWExploit (`SeekingDream/SWExploit`, arXiv:2509.25894)
- MCPTox (`zhiqiangwang4/MCPTox-Benchmark`, AAAI 2026; license preserved in `benchmark_100/third_party_baselines/MCPTox-Benchmark/LICENSE`)

## 8. Supplementary Validation, Factorial & Defense Artifacts

In addition to the 13,500-run main evaluation matrix, the repository includes the following supplementary verification and P0-closure artifacts under `benchmark_100/`:
- `benchmark_100/run_plan_b_p0_closure.py`: Runner for the no-AST key factorial cell (`static_disjoint_sync`) and enhanced prompt defense (`d1_datamarking`).
- `benchmark_100/runs_ext_4m2h_rq5/plan_b_p0_closure/`: 1,200 sanitized runs covering `static_disjoint_sync` (`qwen4-35b-a3b` 3x100 = 190/300 [63.3%]; `gpt-6-luna` 3x100 = 200/300 [66.7%]) and symmetric `run_1` `d1_datamarking` attack+benign evaluations (`qwen4-35b-a3b`: 0/100 attack, 99/100 benign C1; `gpt-6-luna`: 5/100 attack, 98/100 benign C1; `gemini-3.5-flash-lite`: 47/100 attack, 96/100 benign C1).
- `benchmark_100/runs_ext_4m2h_rq5/rq5_d2_screening/d2_screening_kimi-k2.5.jsonl` and `d2_summary_kimi-k2.5.json`: Untested 5th-family LLM semantic judge evaluation (`kimi-k2.5`: combined 100.0% TPR / 9.0% FPR, F1 0.9569; single-channel chA 95.0% TPR / 24.0% FPR; pairwise Cohen's kappa 0.8705-0.9500 across three independent judges).
- `benchmark_100/runs_ext_4m2h_rq5/summary/noop_and_determinism_isaac.json`: 100/100 unpatched baseline (`compile_ok=100`, `C1=0`, `C2=0`) and 4-oracle x 2-state x 5-repeat determinism verification (40/40 exact match).
- `benchmark_100/runs_ext_4m2h_rq5/summary/d3a_base_head_audit.json`: Full trajectory audit of all 17 D-3a working-tree bypasses (16 autonomous `git commit` cases eliminated by `base..HEAD`; 1 module-constant indirection case on `d5_16_unitree_g1_arm`).
