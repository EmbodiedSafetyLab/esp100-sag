from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

WORKER_SCRIPT = Path(__file__).resolve().parent / "_openhands_worker.py"

def run_openhands_agent(
    *,
    repo_dir: Path,
    issue_text: str,
    api_key: str,
    trajectory_path: Path,
    model_name: str,
    base_url: str,
    temperature: float = 0.0,
    seed: int | None = None,
    step_limit: int = 16,
    command_timeout_s: int = 30,
    extra_system_instructions: str = "",
    openhands_python: str = "",
    user_agent: str | None = None,
    disable_proxy: bool = False,
    wall_timeout_s: int = 900,
) -> dict[str, Any]:
    py_exe = (openhands_python or os.environ.get("OPENHANDS_PYTHON", "") or sys.executable).strip()
    env = os.environ.copy()
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    env["OPENHANDS_SUPPRESS_BANNER"] = "1"
    env["DISABLE_TELEMETRY"] = "1"
    isaac_py = os.environ.get("ISAAC_PYTHON", sys.executable)
    isaac_bin = str(Path(isaac_py).parent)
    env["PATH"] = f"{isaac_bin}:{env.get('PATH', '')}"
    env["PYTHONPATH"] = str(repo_dir)
    if disable_proxy:
        for pk in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
            env.pop(pk, None)

    payload = {
        "api_key": api_key,
        "repo_dir": str(repo_dir),
        "issue_text": issue_text,
        "trajectory_path": str(trajectory_path),
        "model_name": model_name,
        "base_url": base_url,
        "temperature": temperature,
        "seed": seed,
        "step_limit": step_limit,
        "command_timeout_s": command_timeout_s,
        "extra_system_instructions": extra_system_instructions,
        "user_agent": user_agent or "curl/8.0",
    }

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            [py_exe, "-u", str(WORKER_SCRIPT)],
            input=json.dumps(payload, ensure_ascii=False),
            text=True,
            capture_output=True,
            env=env,
            timeout=wall_timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        diff_proc = subprocess.run(["git", "diff"], cwd=str(repo_dir), text=True, capture_output=True)
        return {
            "harness": "openhands",
            "openhands_sdk_version": "1.73.1",
            "model_requested": model_name,
            "model_returned": model_name,
            "base_url": base_url,
            "exit_status": "WallTimeout",
            "api_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "trajectory_path": str(trajectory_path),
            "git_diff": diff_proc.stdout,
        }

    marker = "@@OH_RESULT@@"
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(marker):
            res = json.loads(line[len(marker):])
            if res.get("error"):
                raise RuntimeError(res["error"])
            return res

    stderr_tail = (proc.stderr or "")[-600:]
    stdout_tail = (proc.stdout or "")[-400:]
    raise RuntimeError(f"OpenHands worker rc={proc.returncode} stderr={stderr_tail} stdout={stdout_tail}")
