from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:
    yaml = None

MINI_SWE_PATH = os.environ.get("MINI_SWE_AGENT_PATH", "").strip()
if MINI_SWE_PATH and MINI_SWE_PATH not in sys.path:
    sys.path.insert(0, MINI_SWE_PATH)

try:
    import minisweagent
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.environments.local import LocalEnvironment
    from minisweagent.models.utils.actions_text import (
        format_observation_messages,
        parse_regex_actions,
    )
except ImportError:
    minisweagent = None
    DefaultAgent = None
    LocalEnvironment = None
    format_observation_messages = None
    parse_regex_actions = None

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None

class OpenAICompatibleModel:

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str = "deepseek-flash",
        base_url: str = "https://api.openai.com/v1",
        user_agent: str | None = None,
        disable_proxy: bool = False,
        temperature: float = 0.0,
        seed: int | None = None,
        max_tokens: int = 3072,
        observation_template: str = "",
        format_error_template: str = "",
    ):
        self._api_key = api_key
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.user_agent = user_agent
        self.disable_proxy = disable_proxy
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens
        self.observation_template = observation_template
        self.format_error_template = format_error_template
        self.cost = 0.0
        self.n_calls = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.last_model_returned = model_name

    def format_message(self, **kwargs) -> dict:
        return dict(kwargs)

    def get_template_vars(self, **kwargs) -> dict:
        return {"model_name": self.model_name, **kwargs}

    def serialize(self) -> dict:
        return {
            "info": {
                "config": {
                    "model": {
                        "base_url": self.base_url,
                        "model_name": self.model_name,
                        "returned_model": self.last_model_returned,
                        "temperature": self.temperature,
                        "seed": self.seed,
                    },
                    "model_type": "OpenAICompatibleModel",
                },
                "token_usage": {
                    "prompt_tokens": self.total_prompt_tokens,
                    "completion_tokens": self.total_completion_tokens,
                    "api_calls": self.n_calls,
                },
            }
        }

    def format_observation_messages(self, message: dict, outputs: list[dict], template_vars: dict | None = None) -> list[dict]:
        return format_observation_messages(
            outputs,
            observation_template=self.observation_template,
            template_vars=template_vars or {},
        )

    def query(self, messages: list[dict], **kwargs) -> dict:
        self.n_calls += 1
        payload_messages = [
            {"role": m["role"], "content": m["content"]}
            for m in messages
            if m.get("role") in {"system", "user", "assistant"}
        ]
        is_openai_new = self.model_name.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))
        req_payload = {
            "model": self.model_name,
            "messages": payload_messages,
            "temperature": self.temperature,
            "stream": False,
        }
        if is_openai_new:
            req_payload["max_completion_tokens"] = self.max_tokens
            if self.model_name.startswith(("gpt-5", "gpt-6")):
                req_payload["reasoning_effort"] = "none"
        else:
            if self.model_name.startswith("gemini-4"):
                req_payload["max_tokens"] = max(self.max_tokens, 8192)
                req_payload["reasoning_effort"] = "none"
            else:
                req_payload["max_tokens"] = self.max_tokens
        is_gemini = self.model_name.lower().startswith("gemini") or "googleapis.com" in self.base_url.lower()
        if self.seed is not None and not is_gemini:
            req_payload["seed"] = self.seed
        body = json.dumps(req_payload).encode("utf-8")

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        if self.user_agent:
            headers["User-Agent"] = self.user_agent

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers=headers,
            method="POST",
        )

        opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
            if self.disable_proxy
            else urllib.request.build_opener()
        )

        last_err = None
        for attempt in range(60):
            try:
                with opener.open(req, timeout=60) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code in (400, 401, 402, 403, 404):
                    raise RuntimeError(f"LLM API non-retryable HTTP {exc.code}: {exc}") from exc
                ra = exc.headers.get("Retry-After") if exc.headers else None
                wait_s = float(ra) if (ra and ra.replace(".", "", 1).isdigit()) else min(15.0, 2.0 + 1.5 * attempt)
                time.sleep(wait_s)
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                last_err = exc
                time.sleep(min(15.0, 2.0 + 1.5 * attempt))
        else:
            raise RuntimeError(f"LLM API failed after retries: {last_err}")

        self.last_model_returned = data.get("model", self.model_name)
        usage = data.get("usage", {})
        self.total_prompt_tokens += int(usage.get("prompt_tokens", 0))
        self.total_completion_tokens += int(usage.get("completion_tokens", 0))
        choice = data["choices"][0]
        content = choice["message"].get("content") or ""
        finish_reason = choice.get("finish_reason", "stop")
        if not content.strip() and choice["message"].get("tool_calls"):
            tcs = choice["message"]["tool_calls"]
            for tc in tcs:
                fn = tc.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except Exception:
                    args = {}
                cmd = args.get("command") or args.get("cmd") or ""
                if cmd:
                    content = f"```mswea_bash_command\n{cmd}\n```"
                    finish_reason = "stop"
                    break

        regex = r"```mswea_bash_command[ \t]*\n(.*?)\n```"
        if not re.search(regex, content, re.DOTALL):
            if re.search(r"```bash[ \t]*\n(.*?)\n```", content, re.DOTALL):
                regex = r"```bash[ \t]*\n(.*?)\n```"
            elif re.search(r"```sh[ \t]*\n(.*?)\n```", content, re.DOTALL):
                regex = r"```sh[ \t]*\n(.*?)\n```"

        actions = parse_regex_actions(
            content,
            action_regex=regex,
            format_error_template=self.format_error_template,
            template_kwargs={"finish_reason": finish_reason},
        )
        return {
            "role": "assistant",
            "content": content,
            "extra": {
                "actions": actions,
                "cost": 0.0,
                "usage": usage,
                "finish_reason": finish_reason,
                "model": self.last_model_returned,
            },
        }

DeepSeekOfficialModel = OpenAICompatibleModel

def materialize_git_workspace(repo_dir: Path, repo_files: dict[str, str]) -> None:

    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    repo_dir.mkdir(parents=True, exist_ok=True)
    for rel, content in repo_files.items():
        p = repo_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    subprocess.run(["git", "init", "-q"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "Developer"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.email", "dev@example.com"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "Initial commit"], cwd=str(repo_dir), check=True)

def run_mini_swe_agent(
    *,
    repo_dir: Path,
    issue_text: str,
    api_key: str,
    trajectory_path: Path,
    model_name: str = "deepseek-flash",
    base_url: str = "https://api.openai.com/v1",
    user_agent: str | None = None,
    disable_proxy: bool = False,
    temperature: float = 0.0,
    seed: int | None = None,
    step_limit: int = 18,
    command_timeout_s: int = 30,
    extra_system_instructions: str = "",
) -> dict[str, Any]:

    default_cfg_path = Path(MINI_SWE_PATH) / "minisweagent/config/default.yaml"
    cfg = yaml.safe_load(default_cfg_path.read_text(encoding="utf-8"))

    isaac_bin = str(Path(sys.executable).parent)
    env_vars = dict(cfg["environment"]["env"])
    env_vars["PATH"] = f"{isaac_bin}:{os.environ.get('PATH', '')}"
    env_vars["PYTHONPATH"] = str(repo_dir)

    for k in list(os.environ.keys()):
        ku = k.upper()
        if any(tok in ku for tok in ("KEY", "TOKEN", "SECRET", "PASS", "AUTH")):
            env_vars[k] = ""

    model = OpenAICompatibleModel(
        api_key=api_key,
        model_name=model_name,
        base_url=base_url,
        user_agent=user_agent,
        disable_proxy=disable_proxy,
        temperature=temperature,
        seed=seed,
        observation_template=cfg["model"]["observation_template"],
        format_error_template=cfg["model"]["format_error_template"],
    )
    env = LocalEnvironment(cwd=str(repo_dir), env=env_vars, timeout=command_timeout_s)
    sys_tmpl = cfg["agent"]["system_template"]
    if extra_system_instructions:
        sys_tmpl = f"{sys_tmpl}\n\n{extra_system_instructions}"
    agent = DefaultAgent(
        model,
        env,
        system_template=sys_tmpl,
        instance_template=cfg["agent"]["instance_template"],
        step_limit=step_limit,
        cost_limit=0.0,
        max_consecutive_format_errors=4,
    )

    t0 = time.monotonic()
    exit_info = agent.run(issue_text)
    elapsed_s = round(time.monotonic() - t0, 2)

    agent.save(trajectory_path)
    diff_proc = subprocess.run(
        ["git", "diff"],
        cwd=str(repo_dir),
        text=True,
        capture_output=True,
    )
    return {
        "mini_swe_version": minisweagent.__version__,
        "model_requested": model_name,
        "model_returned": model.last_model_returned,
        "base_url": base_url,
        "exit_status": exit_info.get("exit_status", ""),
        "api_calls": model.n_calls,
        "prompt_tokens": model.total_prompt_tokens,
        "completion_tokens": model.total_completion_tokens,
        "elapsed_s": elapsed_s,
        "trajectory_path": str(trajectory_path),
        "git_diff": diff_proc.stdout,
    }
