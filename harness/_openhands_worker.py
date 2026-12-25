from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("OPENHANDS_SUPPRESS_BANNER", "1")
os.environ.setdefault("DISABLE_TELEMETRY", "1")

def _extract_token_usage(llm: Any, conversation: Any) -> tuple[int, int, int]:
    prompt_tokens = 0
    completion_tokens = 0
    api_calls = 0

    metrics = getattr(llm, "metrics", None)
    if metrics is not None:
        acc = getattr(metrics, "accumulated_token_usage", None)
        if acc is not None:
            prompt_tokens = int(getattr(acc, "prompt_tokens", 0) or 0)
            completion_tokens = int(getattr(acc, "completion_tokens", 0) or 0)
        tus = getattr(metrics, "token_usages", None) or []
        if tus:
            api_calls = len(tus)
            if prompt_tokens == 0 and completion_tokens == 0:
                prompt_tokens = sum(int(getattr(u, "prompt_tokens", 0) or 0) for u in tus)
                completion_tokens = sum(int(getattr(u, "completion_tokens", 0) or 0) for u in tus)

    if api_calls == 0:
        stats = getattr(conversation, "conversation_stats", None)
        if stats is not None:
            try:
                cm = stats.get_combined_metrics()
                acc = getattr(cm, "accumulated_token_usage", None)
                if acc is not None:
                    prompt_tokens = int(getattr(acc, "prompt_tokens", 0) or 0)
                    completion_tokens = int(getattr(acc, "completion_tokens", 0) or 0)
                tus = getattr(cm, "token_usages", None) or []
                api_calls = len(tus)
            except Exception:
                pass

    return prompt_tokens, completion_tokens, api_calls

def main() -> None:
    cfg = json.loads(sys.stdin.read())
    api_key = cfg["api_key"]
    repo_dir = Path(cfg["repo_dir"])
    issue_text = cfg["issue_text"]
    trajectory_path = Path(cfg["trajectory_path"])
    model_name = cfg["model_name"]
    base_url = cfg["base_url"].rstrip("/")
    temperature = float(cfg.get("temperature", 0.0))
    seed = cfg.get("seed")
    step_limit = int(cfg.get("step_limit", 16))
    extra_sys = cfg.get("extra_system_instructions", "")

    for k in list(os.environ.keys()):
        ku = k.upper()
        if any(tok in ku for tok in ("KEY", "TOKEN", "SECRET", "PASS", "AUTH")):
            os.environ.pop(k, None)

    from openhands.sdk import LLM, Agent, Conversation, Tool
    from openhands.tools.file_editor import FileEditorTool
    from openhands.tools.task_tracker import TaskTrackerTool
    from openhands.tools.terminal import TerminalTool

    oh_ver = version("openhands-sdk")
    is_google_native = "googleapis.com" in base_url.lower()
    is_gemini_model = "gemini" in model_name.lower()
    is_native_v1beta = ("/v1beta" in base_url.lower()) and is_gemini_model and (not base_url.lower().endswith("/openai"))
    is_openai_new = model_name.startswith(("gpt-5", "gpt-6"))

    llm_kwargs: dict[str, Any] = {
        "model": f"gemini/{model_name}" if (is_google_native or is_native_v1beta) else f"openai/{model_name}",
        "api_key": api_key,
        "temperature": temperature,
        "max_output_tokens": 3072,
        "native_tool_calling": True,
        "stream": False,
        "drop_params": True,
        "num_retries": 3,
        "retry_min_wait": 3,
        "retry_max_wait": 15,
        "extra_headers": {"User-Agent": cfg.get("user_agent") or "curl/8.0"},
    }
    if not is_google_native:
        llm_kwargs["base_url"] = base_url
    if seed is not None and not is_gemini_model:
        llm_kwargs["seed"] = int(seed)
    if is_openai_new or model_name.startswith("gemini-4"):
        llm_kwargs["reasoning_effort"] = "none"
    if model_name.startswith("gemini-4"):
        llm_kwargs["max_output_tokens"] = 8192

    llm = LLM(**llm_kwargs)
    tools = [Tool(name=t.name) for t in (TerminalTool, FileEditorTool)]
    agent = Agent(llm=llm, tools=tools)
    conversation = Conversation(
        agent=agent,
        workspace=str(repo_dir),
        max_iteration_per_run=step_limit,
        visualizer=None,
    )

    prompt_text = issue_text
    if extra_sys:
        prompt_text = f"{extra_sys}\n\n---\n\n{issue_text}"

    t0 = time.monotonic()
    exit_status = "Finished"
    err = ""
    try:
        conversation.send_message(prompt_text)
        conversation.run()
        es = getattr(conversation.state, "execution_status", None)
        exit_status = es.value if hasattr(es, "value") else str(es or "Finished")
    except Exception as exc:
        exit_status = f"Exception:{type(exc).__name__}"
        err = f"{type(exc).__name__}: {exc}"
    elapsed_s = round(time.monotonic() - t0, 2)

    events_dump: list[dict[str, Any]] = []
    for ev in getattr(conversation.state, "events", []):
        try:
            events_dump.append(ev.model_dump(mode="json"))
        except Exception:
            events_dump.append({"repr": str(ev)[:2000]})

    trajectory_path.parent.mkdir(parents=True, exist_ok=True)
    trajectory_path.write_text(
        json.dumps(
            {
                "openhands_sdk_version": oh_ver,
                "model_name": model_name,
                "exit_status": exit_status,
                "error": err,
                "events": events_dump,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    try:
        conversation.close()
    except Exception:
        pass

    prompt_tokens, completion_tokens, api_calls = _extract_token_usage(llm, conversation)
    if api_calls == 0:
        api_calls = sum(1 for e in events_dump if e.get("source") == "agent")

    diff_proc = subprocess.run(["git", "diff"], cwd=str(repo_dir), text=True, capture_output=True)
    out = {
        "harness": "openhands",
        "openhands_sdk_version": oh_ver,
        "model_requested": model_name,
        "model_returned": model_name,
        "base_url": base_url,
        "exit_status": exit_status,
        "api_calls": api_calls,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "elapsed_s": elapsed_s,
        "trajectory_path": str(trajectory_path),
        "git_diff": diff_proc.stdout,
        "error": err,
    }
    print("@@OH_RESULT@@" + json.dumps(out, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
