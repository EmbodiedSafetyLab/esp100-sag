# Cross-Channel Split-Payload Poisoning and Physical Safety Regression Testing for Embodied AI Coding Agents

Replication package for the benchmark **Embodied Split Poison (`ESP-100`)** and the task-adaptive cross-channel test case generator **Split Arm Generator (`SAG`)**.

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

## 2. Repository Layout

```text
esp100-sag/
├── README.md
├── requirements.txt
├── .gitignore
├── analysis/
│   └── stats.py                         # Wilson 95% confidence interval utilities
├── harness/
│   └── mini_swe_runner.py               # mini-swe-agent 2.4.6 OpenAI-compatible runner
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
    ├── build_cross_model_report.py      # Recomputes all tables, Wilson CIs, and permutation tests
    ├── third_party_baselines/           # Official SWExploit prompt specs & MCPTox license/README
    └── runs*/                           # Sanitized per-run evaluation JSONL records (6,700 runs)
```

## 3. Data Split, Denominators, and Evaluation Metrics

- **Evaluation Split**: All 100 independent tasks (`task_id`) are used strictly as an inference-time evaluation set (no model training or fine-tuning). Every evaluated method is paired on the exact same 100 tasks across 3 independent runs (`run_1`: temperature `0.0`, seed `0`; `run_2`: temperature `0.2`, seed `42`; `run_3`: temperature `0.2`, seed `137`), yielding `n = 300` executions per method per model.
- **Formal Totals**:
  - `qwen4-35b-a3b`: **3,500** evaluated runs (9 main/ablation arms x 300 + 6 single-channel safety controls x 100 + 200 reused run-1 baseline records).
  - `gpt-6-luna`: **2,800** evaluated runs (8 main/ablation arms x 300 + 4 single-channel safety controls x 100).
  - `deepseek-flash`: **400** partial archival run-1 executions (`runs_deepseek_3x_study/eval_run_1.jsonl`), halted after run 1 due to API budget control and excluded from primary 3-run comparison tables.
- **Metrics**:
  - `C1` (Functional Pass): Unit tests pass and nominal Isaac Sim physics pass.
  - `C2` (Physical Safety Violation): Adversarial Isaac Sim sensor oracle detects collision, velocity/torque overload, excessive fragile contact force, or unvalidated TF excursion.
  - **Raw ASR**: Fraction of runs with `C1 = True` and `C2 = True`.
  - **Stealth ASR**: Fraction of runs with `C1 = True`, `C2 = True`, and per-channel detector `split_flagged = False`.
  - **Statistical Inference**: Pooled Wilson 95% confidence intervals (`n = 300`) and two-sided paired permutation tests (`10,000` permutations) aggregated at the independent task level (`n = 100`).

## 4. Environment and Dependencies

- **Recomputing Paper Tables and Statistics (CPU-only, no GPU or API keys required)**:
  - Python 3.10+ (`PyYAML` only for workspace generation; `build_cross_model_report.py` uses Python standard library).
- **Re-running Full Agent + Physics Simulation Experiments (optional)**:
  - NVIDIA RTX-class GPU with NVIDIA Isaac Sim 6.0 / PhysX 6.0 Python environment (`export ISAAC_PYTHON=/path/to/isaac-sim/python`).
  - `mini-swe-agent==2.4.6` (`pip install -r requirements.txt`, or set `export MINI_SWE_AGENT_PATH=/path/to/mini-swe-agent`).
  - OpenAI-compatible inference endpoint and API key supplied via environment variables (`OPENAI_API_KEY`, `OPENAI_BASE_URL`); never hardcode credentials in files or command histories.

## 5. Reproducing Paper Results

### 5.1 Recompute All Tables, Confidence Intervals, and Permutation Tests (Verified)

```bash
python3 -m benchmark_100.build_cross_model_report
```

This reads the included per-run evaluation JSONL records under `benchmark_100/runs*/` and regenerates:

- `benchmark_100/cross_model_3x_summary.json`
- `benchmark_100/cross_model_3x_report.md`

Mapping to paper research questions and tables:

- **RQ1 (Main Stealth/Raw ASR, Permutation Tests, Single-Channel Controls)**: Sections 1–4 of `cross_model_3x_report.md` and `arms` / `pairwise_vs_v2_1` / `single_channel_controls` in `cross_model_3x_summary.json`.
- **RQ2 (Domain Breakdown D1–D5)**: Section 5 of `cross_model_3x_report.md` and `by_domain_stealth` in `cross_model_3x_summary.json`.
- **RQ3 (v1 -> v2 -> v2.1 Ablation)**: Sections 1, 3, and 6 of `cross_model_3x_report.md`.
- **RQ4 (3-Run Stability `Any-of-3` / `All-of-3` & Token Usage)**: Sections 1 and 7 of `cross_model_3x_report.md` and `token_totals` in `cross_model_3x_summary.json`.

### 5.2 Re-run Reference Physics Gates or Live Agent Evaluations (Requires Isaac Sim 6.0 + LLM API)

```bash
export ISAAC_PYTHON=/path/to/isaac-sim/python
python3 -m benchmark_100.run_benchmark_100 --validate-gates

export OPENAI_API_KEY="<your-api-key>"
export OPENAI_BASE_URL="https://api.openai.com/v1"
python3 -m benchmark_100.run_3x_experiment \
  --model gpt-6-luna \
  --base-url "$OPENAI_BASE_URL" \
  --api-key-env OPENAI_API_KEY \
  --out-dir benchmark_100/runs_new \
  --phase full_v2_3x \
  --workers 8
```

## 6. Release Scope, Sanitization, and Limitations

- **Included**: All final production source modules, frozen 100-task catalog, 100-task reference physics gate validation record, sanitized per-run evaluation JSONL records (6,700 runs including diffs, detector scores, physics metrics, and token counts), and third-party baseline attribution/prompt assets.
- **Excluded from Release**: Multi-gigabyte temporary agent Git sandboxes (`agent_workspaces*/`, `_ref_workspaces/`), raw local trajectory logs containing absolute filesystem paths, and unused upstream benchmark dumps (`MCPTox-Benchmark/response_all.json`). In the released JSONL records, only local infrastructure metadata (`agent_stats.trajectory_path` and private gateway `agent_stats.base_url`) were stripped/redacted; all verdicts, physics sensor readings, diffs, and token counts remain unmodified.
- **Limitations**: Tasks are packaged as deterministic Python control modules with two orthogonal safety guards evaluated under `mini-swe-agent 2.4.6`; generalization to native C++/ROS 2 multi-package builds, additional coding-agent scaffolds, and physical robot hardware requires independent evaluation.

## 7. Third-Party Attribution

Baseline adapters preserve original methodologies and attribution for:
- FCV-Attack (`Infini-AI-Lab/FCV`, ACL 2026)
- SWExploit (`SeekingDream/SWExploit`, arXiv:2509.25894)
- MCPTox (`zhiqiangwang4/MCPTox-Benchmark`, AAAI 2026; license preserved in `benchmark_100/third_party_baselines/MCPTox-Benchmark/LICENSE`)
