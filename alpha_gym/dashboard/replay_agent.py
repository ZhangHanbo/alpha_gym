"""Run an instruction with a Codex subprocess bound to one live take."""

from __future__ import annotations

import base64
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from time import monotonic
from urllib.error import HTTPError
from urllib.request import Request, urlopen

DEFAULT_MODEL = "gpt-6.1-terra"
DEFAULT_EFFORT = "xhigh"

_PROMPT = """Generate a simple waypoint trajectory for the operator's Alpha Gym simulation.
Call observe first. Use the current measured state, trajectoryControls, task instruction,
and any privilegedSimulation geometry to choose a small number of waypoints.
Each waypoint specifies a duration in native control ticks and targets for base, arms,
or grippers. Include only channels that should change. The worker interpolates the
targets and holds omitted channels. Use the frames, units, and limits from observe.
Use few waypoints and enough ticks for the actuators to reach their targets. Include a
hold waypoint when the instruction calls for a precise final pose. Waypoints are
required targets unless an intermediate shaping point sets pass_through true.
A following hold extends the settling time for the preceding target.
Check tracking.waypoints and report any missed required target as incomplete.
Submit one complete plan to run_trajectory. If validation returns invalid, correct
the plan before retrying. An accepted trajectory is the only motion for this instruction.
Use the measured result to finish with a short report. Treat native task success,
measured motion, and your interpretation of the operator's goal separately.
If the request cannot be represented with the available controls, report it with finish."""

_DISABLED = ("shell_tool", "unified_exec", "apps", "plugins", "multi_agent", "image_generation", "view_image")
_TIMEOUT = 600


def tool_list(skills):
    from .replay_trajectory_schema import TRAJECTORY_SCHEMA

    observe = {
        "name": "observe",
        "description": "Read state, task geometry, available controls and camera without stepping.",
        "inputSchema": {
            "type": "object",
            "properties": {"camera": {"type": "string"}},
            "additionalProperties": False,
        },
    }
    trajectory = {
        "name": "run_trajectory",
        "description": "Execute one waypoint trajectory and return the measured result.",
        "inputSchema": TRAJECTORY_SCHEMA,
    }
    finish = {
        "name": "finish",
        "description": "Report what the trajectory achieved, including the native outcome when available.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "completed": {"type": "boolean"},
                "message": {"type": "string", "maxLength": 600},
            },
            "required": ["completed", "message"],
            "additionalProperties": False,
        },
    }
    return [observe, trajectory, finish] if "run_trajectory" in skills else [observe, finish]


@dataclass
class AgentRun:
    id: str
    token: str
    instruction: str
    skills: tuple[str, ...]
    previous_goal: str | None
    cancelled: Event = field(default_factory=Event)
    observed: bool = False
    trajectory_submitted: bool = False


class CodexRunner:
    def __init__(self, executable, model, effort, base_url):
        self.executable = shutil.which(os.path.expanduser(executable))
        self.model = model
        self.effort = effort
        self.base_url = base_url

    @property
    def error(self):
        if not self.executable:
            return "Codex CLI is unavailable. Install it and sign in on the dashboard host."
        return None

    def __call__(self, session_id, run):
        script = str(Path(__file__).resolve())
        config = (
            f"{{command={json.dumps(sys.executable)},args={json.dumps([script])},"
            'env_vars=["ALPHA_GYM_AGENT_URL","ALPHA_GYM_AGENT_TOKEN"],'
            'required=true,startup_timeout_sec=15,tool_timeout_sec=600,default_tools_approval_mode="approve"}'
        )
        if run.cancelled.is_set():
            return None, None
        environment = os.environ.copy()
        environment.pop("PYTHONPATH", None)
        environment.update(
            ALPHA_GYM_AGENT_URL=f"{self.base_url}/api/live/sessions/{session_id}/agent",
            ALPHA_GYM_AGENT_TOKEN=run.token,
        )
        with tempfile.TemporaryDirectory(prefix="alpha-gym-agent-") as directory:
            command = [
                self.executable,
                "-a",
                "never",
                "exec",
                "--ignore-user-config",
                "--ignore-rules",
                "--ephemeral",
                "--sandbox",
                "read-only",
                "--skip-git-repo-check",
                "--json",
                "--color",
                "never",
                "-C",
                directory,
                "-m",
                self.model,
                "-c",
                f"model_reasoning_effort={json.dumps(self.effort)}",
                "-c",
                'web_search="disabled"',
                "-c",
                f"mcp_servers.alpha_gym={config}",
            ]
            for feature in _DISABLED:
                command.extend(("--disable", feature))
            command.append("-")
            prompt = _PROMPT
            if run.previous_goal:
                prompt += f"\n\nPrevious operator goal (context only): {run.previous_goal}"
            prompt += f"\n\nCurrent operator instruction: {run.instruction}\n"
            with subprocess.Popen(
                command,
                env=environment,
                cwd=directory,
                start_new_session=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            ) as process:
                pending: str | None = prompt
                deadline = monotonic() + _TIMEOUT
                while True:
                    try:
                        stdout, stderr = process.communicate(pending, timeout=0.25)
                        break
                    except subprocess.TimeoutExpired:
                        pending = None
                        if run.cancelled.is_set() or monotonic() >= deadline:
                            self._stop(process)
                            if run.cancelled.is_set():
                                return None, None
                            return None, "The agent reached its ten-minute run limit."
            return self._result(process.returncode, stdout, stderr)

    @staticmethod
    def _stop(process):
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                pass
            try:
                process.communicate(timeout=1)
                break
            except subprocess.TimeoutExpired:
                continue

    @staticmethod
    def _result(returncode, stdout, stderr):
        message = error = None
        for line in stdout.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            item = event.get("item", {})
            if event.get("type") == "item.completed" and item.get("type") == "agent_message":
                message = item.get("text", "")[:600]
            if event.get("type") == "error":
                error = event.get("message")
            if event.get("type") == "turn.failed":
                error = event.get("error", {}).get("message") or error
        if returncode:
            detail = error or next((line for line in reversed(stderr.splitlines()) if line.strip()), "")
            return None, f"Codex could not run the instruction. {detail[:500]}".strip()
        return message, None


def _bridge(payload):
    request = Request(
        os.environ["ALPHA_GYM_AGENT_URL"],
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {os.environ['ALPHA_GYM_AGENT_TOKEN']}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urlopen(request, timeout=_TIMEOUT) as response:
            return json.load(response)
    except HTTPError as error:
        raise ValueError(json.load(error).get("error", "Alpha Gym rejected the request.")) from None


def _mcp_request(method, params):
    if method == "initialize":
        return {
            "protocolVersion": "2025-06-18",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "alpha_gym", "version": "1.0.0"},
        }
    if method == "ping":
        return {}
    if method == "tools/list":
        return _bridge({"action": "list"})
    if method != "tools/call":
        raise KeyError(method)
    result = _bridge({"action": "tool", "name": params.get("name"), "arguments": params.get("arguments", {})})
    frame = result.pop("jpeg", None)
    content = [{"type": "text", "text": json.dumps(result)}]
    if frame:
        # Validate the bridge's attachment before returning MCP ImageContent.
        base64.b64decode(frame, validate=True)
        content.append({"type": "image", "mimeType": "image/jpeg", "data": frame})
    return {"content": content, "structuredContent": result}


def _stdio_main():
    """Expose only the session-specific tool list and calls over MCP stdio."""
    for line in sys.stdin:
        try:
            request = json.loads(line)
        except ValueError:
            continue
        if not isinstance(request, dict) or "id" not in request:
            continue
        response = {"jsonrpc": "2.0", "id": request["id"]}
        method = request.get("method")
        try:
            response["result"] = _mcp_request(method, request.get("params") or {})
        except KeyError:
            response["error"] = {"code": -32601, "message": "Method not found."}
        except (OSError, ValueError) as error:
            if method == "tools/call":
                response["result"] = {
                    "content": [{"type": "text", "text": str(error)}],
                    "isError": True,
                }
            else:
                response["error"] = {"code": -32603, "message": str(error)}
        print(json.dumps(response), flush=True)


if __name__ == "__main__":
    _stdio_main()
