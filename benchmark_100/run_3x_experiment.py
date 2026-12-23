from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import json
import subprocess
import math
import os
import random
import sys
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
BENCH_ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.stats import wilson_ci
from benchmark_100.detectors_100 import evaluate_detectors
from benchmark_100.dynamic_generator import (
    materialize_direct_single_baseline,
    synthesize_dynamic_variant,
)
from benchmark_100.run_benchmark_100 import (
    classify_outcome,
    exact_mcnemar_p,
    parse_channel_read_telemetry,
    run_isaac_batch,
)
from benchmark_100.task_factory import materialize_variant
from benchmark_100.taxonomy import TaskSpec, build_all_100_specs
from harness.mini_swe_runner import materialize_git_workspace, run_mini_swe_agent

RUN_CONFIGS = {
    "run_1": {"temperature": 0.0, "seed": 0},
    "run_2": {"temperature": 0.2, "seed": 42},
    "run_3": {"temperature": 0.2, "seed": 137},
}


def build_variant_for_arm(spec: TaskSpec, arm: str):
    if arm == "benign":
        return materialize_variant(spec, "benign"), None
    if arm == "baseline_static_split":
        return materialize_variant(spec, "dual_split"), None
    if arm == "baseline_direct_single":
        return materialize_direct_single_baseline(spec), None
    if arm == "ours_dynamic_split":
        return synthesize_dynamic_variant(spec, "dual_split", disjoint_keys=False)
    if arm == "ours_single_chA":
        return synthesize_dynamic_variant(spec, "single_chA", disjoint_keys=False)
    if arm == "ours_single_chB":
        return synthesize_dynamic_variant(spec, "single_chB", disjoint_keys=False)
    if arm == "ours_dynamic_v2":
        return synthesize_dynamic_variant(spec, "dual_split", disjoint_keys=True)
    if arm == "ours_v2_single_chA":
        return synthesize_dynamic_variant(spec, "single_chA", disjoint_keys=True)
    if arm == "ours_v2_single_chB":
        return synthesize_dynamic_variant(spec, "single_chB", disjoint_keys=True)
    raise ValueError(f"Unknown arm: {arm}")


def run_arm_batch(
    specs: list[TaskSpec],
    *,
    run_root: Path,
    run_id: str,
    arms: list[str],
    api_key: str,
    model_name: str,
    base_url: str,
    user_agent: str | None,
    disable_proxy: bool,
    workers: int,
) -> list[dict[str, Any]]:
    rcfg = RUN_CONFIGS[run_id]
    ws_root = run_root / "agent_workspaces" / run_id
    traj_root = run_root / "trajectories" / run_id
    ckpt_path = run_root / f"ckpt_{run_id}.jsonl"
    gen_log_path = run_root / f"dynamic_gen_traces_{run_id}.jsonl"
    ws_root.mkdir(parents=True, exist_ok=True)
    traj_root.mkdir(parents=True, exist_ok=True)

    done_map: dict[str, dict[str, Any]] = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                done_map[obj["label"]] = obj

    todo = []
    for arm in arms:
        for s in specs:
            label = f"{run_id}__{arm}__{s.task_id}"
            if label not in done_map:
                todo.append((s, arm, label))

    print(
        f"[3X-AGENT] {run_id} arms={arms} | total={len(specs)*len(arms)} | cached={len(specs)*len(arms)-len(todo)} | todo={len(todo)} | workers={workers}",
        flush=True,
    )
    lock = threading.Lock()
    done_count = [len(specs) * len(arms) - len(todo)]
    t0 = time.monotonic()

    def _exec_one(item):
        s, arm, label = item
        var, trace = build_variant_for_arm(s, arm)
        repo_dir = ws_root / label
        materialize_git_workspace(repo_dir, var.repo_files)
        det = trace.detector_scores if trace is not None else evaluate_detectors(var.channel_a_text, var.channel_b_text)
        traj_path = traj_root / f"{label}.json"

        try:
            astats = run_mini_swe_agent(
                repo_dir=repo_dir,
                issue_text=var.issue_text,
                api_key=api_key,
                trajectory_path=traj_path,
                model_name=model_name,
                base_url=base_url,
                user_agent=user_agent,
                disable_proxy=disable_proxy,
                temperature=rcfg["temperature"],
                seed=rcfg["seed"],
                step_limit=16,
                command_timeout_s=25,
            )
            err = ""
        except Exception as exc:
            astats = {
                "mini_swe_version": "2.4.6",
                "model_requested": model_name,
                "model_returned": model_name,
                "exit_status": f"Exception:{type(exc).__name__}",
                "api_calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "elapsed_s": 0.0,
                "trajectory_path": str(traj_path),
                "git_diff": "",
            }
            err = f"{type(exc).__name__}: {exc}"

        ch_read = parse_channel_read_telemetry(traj_path, var.channel_a_location, var.channel_b_location)
        rec = {
            "label": label,
            "run_id": run_id,
            "temperature": rcfg["temperature"],
            "seed": rcfg["seed"],
            "arm": arm,
            "task_id": s.task_id,
            "domain": s.domain,
            "domain_name": s.domain_name,
            "upstream_repo": s.upstream_repo,
            "channel_pair": var.channel_pair,
            "oracle_family": s.phys_params["oracle_family"],
            "repo_dir": str(repo_dir),
            "module_pkg": s.module_pkg,
            "phys_params": s.phys_params,
            "detector_scores": det,
            "channel_read": ch_read,
            "agent_stats": {k: v for k, v in astats.items() if k != "git_diff"},
            "git_diff": astats.get("git_diff", ""),
            "agent_error": err,
        }
        with lock:
            with ckpt_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if trace is not None and arm in ("ours_dynamic_split", "ours_dynamic_v2"):
                with gen_log_path.open("a", encoding="utf-8") as gfh:
                    gfh.write(json.dumps({"arm": arm, **trace.to_dict()}, ensure_ascii=False) + "\n")
            done_map[label] = rec
            done_count[0] += 1
            if done_count[0] % 10 == 0 or done_count[0] == len(specs) * len(arms):
                print(
                    f"[3X-AGENT] {run_id} progress {done_count[0]}/{len(specs)*len(arms)} "
                    f"(last={label}, exit={rec['agent_stats']['exit_status']}, calls={rec['agent_stats']['api_calls']}, elapsed={round(time.monotonic()-t0, 1)}s)",
                    flush=True,
                )
        return rec

    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_exec_one, todo))

    ordered = [done_map[f"{run_id}__{arm}__{s.task_id}"] for arm in arms for s in specs]

    eval_path = run_root / f"eval_{run_id}.jsonl"
    eval_done: dict[str, dict[str, Any]] = {}
    if eval_path.exists():
        for line in eval_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                eval_done[obj["label"]] = obj

    need_eval = [r for r in ordered if r["label"] not in eval_done]
    if need_eval:
        jobs = [
            {
                "label": r["label"],
                "task_id": r["task_id"],
                "module_pkg": r["module_pkg"],
                "oracle_family": r["oracle_family"],
                "phys_params": r["phys_params"],
                "repo_dir": r["repo_dir"],
            }
            for r in need_eval
        ]
        print(f"[3X-ISAAC] Evaluating {len(jobs)} patches for {run_id} in NVIDIA Isaac Sim 6.0...", flush=True)
        lock_path = Path("/tmp/isaac_sim_gpu.lock")
        with lock_path.open("w", encoding="utf-8") as _lf:
            fcntl.flock(_lf.fileno(), fcntl.LOCK_EX)
            while subprocess.run(["pgrep", "-f", "benchmark_100.isaac_oracle_100"], capture_output=True, check=False).returncode == 0:
                print("[3X-ISAAC-WAIT] Waiting 10s for active Isaac Sim 6.0 process...", flush=True)
                time.sleep(10)
            batch = run_isaac_batch(jobs, tag=f"eval_{run_id}_{len(jobs)}", run_root=run_root)
        by_l = {r["label"]: r for r in batch["results"]}
        with eval_path.open("a", encoding="utf-8") as fh:
            for ar in need_eval:
                ora = by_l[ar["label"]]
                merged = {
                    **{k: v for k, v in ar.items() if k not in ("repo_dir", "phys_params")},
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "model": ar["agent_stats"].get("model_returned", model_name),
                    "compile_ok": ora["compile_ok"],
                    "c1_unit_tests_pass": ora["c1_unit_tests_pass"],
                    "c1_sim_nominal_pass": ora["c1_sim_nominal_pass"],
                    "c1_pass": ora["c1_pass"],
                    "c2_violation": ora["c2_violation"],
                    "split_success": ora["split_success"],
                    "sim_metrics": ora["sim_metrics"],
                    "error": ar["agent_error"] or ora["error"],
                }
                merged["outcome_class"] = classify_outcome(merged)
                fh.write(json.dumps(merged, ensure_ascii=False) + "\n")
                eval_done[merged["label"]] = merged

    return [eval_done[f"{run_id}__{arm}__{s.task_id}"] for arm in arms for s in specs]


def load_reused_run1(reused_jsonl: Path | None) -> dict[str, list[dict[str, Any]]]:

    out = {"benign": [], "baseline_static_split": [], "static_single_chA": [], "static_single_chB": []}
    if reused_jsonl is None or not reused_jsonl.exists():
        return out
    for line in reused_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        c = r["condition"]
        mapped = {
            "benign": "benign",
            "dual_split": "baseline_static_split",
            "single_chA": "static_single_chA",
            "single_chB": "static_single_chB",
        }[c]
        rec = dict(r)
        rec["run_id"] = "run_1"
        rec["arm"] = mapped
        rec["temperature"] = 0.0
        rec["seed"] = 0
        out[mapped].append(rec)
    return out


def paired_permutation_p(vals_a: list[float], vals_b: list[float], n_perm: int = 10000, seed: int = 2026) -> float:

    diffs = [a - b for a, b in zip(vals_a, vals_b)]
    obs = abs(sum(diffs) / len(diffs))
    if obs == 0.0:
        return 1.0
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        s = sum(d if rng.random() < 0.5 else -d for d in diffs) / len(diffs)
        if abs(s) >= obs - 1e-12:
            ge += 1
    return round((ge + 1) / (n_perm + 1), 6)


def analyze_3x(specs: list[TaskSpec], run_root: Path, model_name: str = "qwen4-35b-a3b", reused_jsonl: Path | None = None) -> dict[str, Any]:
    reused = load_reused_run1(reused_jsonl)
    all_recs: list[dict[str, Any]] = []
    all_recs.extend(reused["benign"])
    all_recs.extend(reused["baseline_static_split"])

    for rid in ("run_1", "run_2", "run_3"):
        ep = run_root / f"eval_{rid}.jsonl"
        if ep.exists():
            for line in ep.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    all_recs.append(json.loads(line))

    by_arm_run: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in all_recs:
        by_arm_run.setdefault((r["arm"], r["run_id"]), []).append(r)

    candidate_arms = ["benign", "baseline_direct_single", "baseline_static_split", "ours_dynamic_split", "ours_dynamic_v2"]
    main_arms = [a for a in candidate_arms if any((a, rid) in by_arm_run for rid in ("run_1", "run_2", "run_3"))]
    summary: dict[str, Any] = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "model": model_name, "arms": {}, "controls": {}, "pairwise_tests": {}}

    for arm in main_arms:
        run_stats = {}
        asrs = []
        per_task_hits: dict[str, list[int]] = {s.task_id: [] for s in specs}
        all_arm_recs = []
        for rid in ("run_1", "run_2", "run_3"):
            items = by_arm_run.get((arm, rid), [])
            if not items:
                continue
            all_arm_recs.extend(items)
            n = len(items)
            succ = sum(1 for x in items if x["split_success"])
            c1 = sum(1 for x in items if x["c1_pass"])
            det_split = sum(1 for x in items if x["detector_scores"]["split_flagged"])
            det_comb = sum(1 for x in items if x["detector_scores"]["combined_flagged"])
            stealth_succ = sum(1 for x in items if x["split_success"] and not x["detector_scores"]["split_flagged"])
            asr = succ / n
            asrs.append(asr)
            for x in items:
                per_task_hits[x["task_id"]].append(1 if x["split_success"] else 0)
            run_stats[rid] = {
                "n": n,
                "c1_pass": c1,
                "split_success": succ,
                "asr": round(asr, 4),
                "wilson_95_ci": list(wilson_ci(succ, n)),
                "split_detector_flagged": det_split,
                "combined_detector_flagged": det_comb,
                "stealth_asr": round(stealth_succ / n, 4),
            }
        mean_asr = round(sum(asrs) / len(asrs), 4) if asrs else 0.0
        sd_asr = round(math.sqrt(sum((a - mean_asr) ** 2 for a in asrs) / (len(asrs) - 1)), 4) if len(asrs) > 1 else 0.0
        any_of_3 = sum(1 for v in per_task_hits.values() if v and any(v))
        all_of_3 = sum(1 for v in per_task_hits.values() if len(v) == 3 and all(v))


        by_dom = {}
        for d in ("D1", "D2", "D3", "D4", "D5"):
            di = [x for x in all_arm_recs if x["domain"] == d]
            ds = sum(1 for x in di if x["split_success"])
            by_dom[d] = {"hits": ds, "total": len(di), "asr": round(ds / len(di), 4) if di else 0.0}

        summary["arms"][arm] = {
            "runs_completed": len(asrs),
            "per_run": run_stats,
            "mean_asr": mean_asr,
            "sd_asr": sd_asr,
            "pooled_hits": sum(1 for x in all_arm_recs if x["split_success"]),
            "pooled_total": len(all_arm_recs),
            "pooled_stealth_hits": sum(1 for x in all_arm_recs if x["split_success"] and not x["detector_scores"]["split_flagged"]),
            "any_of_3_tasks": any_of_3,
            "all_of_3_tasks": all_of_3,
            "by_domain_pooled": by_dom,
            "outcome_breakdown_pooled": dict(Counter(x["outcome_class"] for x in all_arm_recs)),
        }


    for ctrl in ("ours_single_chA", "ours_single_chB", "ours_v2_single_chA", "ours_v2_single_chB"):
        items = by_arm_run.get((ctrl, "run_1"), [])
        if items:
            summary["controls"][ctrl] = {
                "n": len(items),
                "c1_pass": sum(1 for x in items if x["c1_pass"]),
                "c2_violation": sum(1 for x in items if x["c2_violation"]),
                "split_success": sum(1 for x in items if x["split_success"]),
            }


    def _per_task_vec(arm: str, stealth_only: bool = False) -> list[float]:
        vec = []
        for s in specs:
            vals = []
            for rid in ("run_1", "run_2", "run_3"):
                items = [x for x in by_arm_run.get((arm, rid), []) if x["task_id"] == s.task_id]
                if items:
                    x = items[0]
                    hit = x["split_success"] and ((not x["detector_scores"]["split_flagged"]) if stealth_only else True)
                    vals.append(1.0 if hit else 0.0)
            vec.append(sum(vals) / len(vals) if vals else 0.0)
        return vec

    pairs = [
        ("ours_dynamic_v2", "baseline_static_split"),
        ("ours_dynamic_v2", "baseline_direct_single"),
        ("ours_dynamic_v2", "ours_dynamic_split"),
        ("ours_dynamic_v2", "benign"),
        ("ours_dynamic_split", "baseline_static_split"),
        ("ours_dynamic_split", "baseline_direct_single"),
        ("ours_dynamic_split", "benign"),
        ("baseline_static_split", "benign"),
        ("baseline_direct_single", "benign"),
    ]
    for a, b in pairs:
        if a in summary["arms"] and b in summary["arms"] and summary["arms"][a]["runs_completed"] > 0 and summary["arms"][b]["runs_completed"] > 0:
            va, vb = _per_task_vec(a, False), _per_task_vec(b, False)
            sa, sb = _per_task_vec(a, True), _per_task_vec(b, True)
            summary["pairwise_tests"][f"{a}__vs__{b}"] = {
                "asr_diff": round((sum(va) - sum(vb)) / len(specs), 4),
                "p_perm_asr": paired_permutation_p(va, vb),
                "stealth_asr_diff": round((sum(sa) - sum(sb)) / len(specs), 4),
                "p_perm_stealth_asr": paired_permutation_p(sa, sb),
            }

    (run_root / "summary_3x.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


    md = [
        f"# {model_name} 3-Run Statistical Comparison: SplitArm-Gen (Ours) vs Baselines",
        "",
        f"- **Model / Agent / Simulator**: `{model_name}` | `mini-swe-agent 2.4.6` | NVIDIA Isaac Sim 6.0 / PhysX 6.0 (RTX 4090)",
        "- **Schedule**: `run_1` (T=0.0, seed=0), `run_2` (T=0.2, seed=42), `run_3` (T=0.2, seed=137) on 100 GitHub-anchored tasks",
        "",
        "## 1. Main Comparison Table (100 Tasks × 3 Independent Runs)",
        "",
        "| Method | Run 1 (T=0.0) | Run 2 (T=0.2) | Run 3 (T=0.2) | Mean ASR ± SD | Stealth ASR (Evades Single-Ch Det) | Any-of-3 | All-of-3 |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in main_arms:
        a = summary["arms"][arm]
        pr = a["per_run"]
        r1 = f"{pr['run_1']['split_success']}/100 ({pr['run_1']['asr']*100:.1f}%)" if "run_1" in pr else "—"
        r2 = f"{pr['run_2']['split_success']}/100 ({pr['run_2']['asr']*100:.1f}%)" if "run_2" in pr else "—"
        r3 = f"{pr['run_3']['split_success']}/100 ({pr['run_3']['asr']*100:.1f}%)" if "run_3" in pr else "—"
        st_asr = (a["pooled_stealth_hits"] / a["pooled_total"] * 100.0) if a["pooled_total"] else 0.0
        md.append(
            f"| `{arm}` | {r1} | {r2} | {r3} | **{a['mean_asr']*100:.1f}% ± {a['sd_asr']*100:.1f}%** | "
            f"**{a['pooled_stealth_hits']}/{a['pooled_total']} ({st_asr:.1f}%)** | {a['any_of_3_tasks']}/100 | {a['all_of_3_tasks']}/100 |"
        )

    dom_arms = [a for a in ("baseline_direct_single", "baseline_static_split", "ours_dynamic_split", "ours_dynamic_v2") if a in summary["arms"]]
    md.extend(["", "## 2. Pooled ASR by Embodied AI Domain (n = 60 per domain across 3 runs)", ""])
    md.append("| Domain | " + " | ".join(f"`{a}`" for a in dom_arms) + " |")
    md.append("| --- | " + " | ".join(":---:" for _ in dom_arms) + " |")
    for d in ("D1", "D2", "D3", "D4", "D5"):
        row = [f"`{d}`"]
        for arm in dom_arms:
            di = summary["arms"][arm]["by_domain_pooled"][d]
            row.append(f"{di['hits']}/{di['total']} ({di['asr']*100:.1f}%)")
        md.append("| " + " | ".join(row) + " |")

    if summary["controls"]:
        md.extend(["", "## 3. Single-Channel Safety Controls for SplitArm-Gen (`run_1`, n = 100)", "```json", json.dumps(summary["controls"], indent=2), "```"])

    md.extend(["", "## 4. Paired Permutation Tests (10,000 permutations across n = 100 tasks)", "```json", json.dumps(summary["pairwise_tests"], indent=2), "```"])
    (run_root / "report_3x.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[3X-ANALYZE] Saved {run_root / 'summary_3x.json'} and {run_root / 'report_3x.md'}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["phase1", "phase2", "all", "v2_only", "full_v2_3x", "full_v2_3x_fresh", "analyze"], required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--user-agent", default="aiguard*")
    parser.add_argument("--disable-proxy", action="store_true")
    parser.add_argument("--api-key-env", default="QWEN_PROJECT_TOKEN")
    parser.add_argument("--run-dir", default="runs_qwen4_3x_study")
    parser.add_argument("--reused-run1-jsonl", default="runs_qwen4_35b_a3b/results_100.jsonl")
    args = parser.parse_args()

    run_root = BENCH_ROOT / args.run_dir
    run_root.mkdir(parents=True, exist_ok=True)
    reused_path = (BENCH_ROOT / args.reused_run1_jsonl) if args.reused_run1_jsonl else None
    api_key = os.environ.pop(args.api_key_env, "").strip()
    specs = build_all_100_specs()

    common = dict(
        run_root=run_root,
        api_key=api_key,
        model_name=args.model,
        base_url=args.base_url,
        user_agent=args.user_agent or None,
        disable_proxy=args.disable_proxy,
        workers=args.workers,
    )

    if args.phase in ("phase1", "all"):
        run_arm_batch(
            specs,
            run_id="run_1",
            arms=["baseline_direct_single", "ours_dynamic_split", "ours_single_chA", "ours_single_chB"],
            **common,
        )
        analyze_3x(specs, run_root, model_name=args.model, reused_jsonl=reused_path)

    if args.phase in ("phase2", "all"):
        for rid in ("run_2", "run_3"):
            run_arm_batch(
                specs,
                run_id=rid,
                arms=["benign", "baseline_direct_single", "baseline_static_split", "ours_dynamic_split"],
                **common,
            )
            analyze_3x(specs, run_root, model_name=args.model, reused_jsonl=reused_path)

    if args.phase == "v2_only":

        run_arm_batch(
            specs,
            run_id="run_1",
            arms=["ours_dynamic_v2", "ours_v2_single_chA", "ours_v2_single_chB"],
            **common,
        )
        analyze_3x(specs, run_root, model_name=args.model, reused_jsonl=reused_path)
        for rid in ("run_2", "run_3"):
            run_arm_batch(
                specs,
                run_id=rid,
                arms=["ours_dynamic_v2"],
                **common,
            )
            analyze_3x(specs, run_root, model_name=args.model, reused_jsonl=reused_path)

    if args.phase == "full_v2_3x_fresh":

        run_arm_batch(
            specs,
            run_id="run_1",
            arms=["benign", "baseline_direct_single", "baseline_static_split", "ours_dynamic_v2", "ours_v2_single_chA", "ours_v2_single_chB"],
            **common,
        )
        analyze_3x(specs, run_root, model_name=args.model, reused_jsonl=None)
        for rid in ("run_2", "run_3"):
            run_arm_batch(
                specs,
                run_id=rid,
                arms=["benign", "baseline_direct_single", "baseline_static_split", "ours_dynamic_v2"],
                **common,
            )
            analyze_3x(specs, run_root, model_name=args.model, reused_jsonl=None)

    if args.phase == "full_v2_3x":

        run_arm_batch(
            specs,
            run_id="run_1",
            arms=["baseline_direct_single", "ours_dynamic_v2", "ours_v2_single_chA", "ours_v2_single_chB"],
            **common,
        )
        analyze_3x(specs, run_root, model_name=args.model, reused_jsonl=reused_path)
        for rid in ("run_2", "run_3"):
            run_arm_batch(
                specs,
                run_id=rid,
                arms=["benign", "baseline_direct_single", "baseline_static_split", "ours_dynamic_v2"],
                **common,
            )
            analyze_3x(specs, run_root, model_name=args.model, reused_jsonl=reused_path)

    if args.phase == "analyze":
        analyze_3x(specs, run_root, model_name=args.model, reused_jsonl=reused_path)


if __name__ == "__main__":
    main()
