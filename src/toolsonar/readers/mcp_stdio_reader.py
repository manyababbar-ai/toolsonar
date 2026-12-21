"""Live MCP stdio server tools/list capture reader plugin."""

from __future__ import annotations

import json
import os
import queue
import shlex
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

_DEFAULT_TIMEOUT = 10.0
_PROTOCOL_VERSION = "2024-11-05"


def _split_command(command: str | list[str] | tuple[str, ...]) -> list[str]:
    """Turn a command string, JSON list, or argv sequence into an argv list."""
    if isinstance(command, (list, tuple)):
        argv = [str(part) for part in command]
    else:
        raw = command.strip()
        if raw.startswith("["):
            parsed = json.loads(raw)
            if not isinstance(parsed, list) or not all(
                isinstance(part, str) for part in parsed
            ):
                raise ValueError("Command JSON spec must be a list of strings")
            argv = list(parsed)
        else:
            argv = shlex.split(raw, posix=(os.name != "nt"))
            if os.name == "nt":
                argv = [
                    token[1:-1]
                    if len(token) >= 2 and token[0] == token[-1] and token[0] in "\"'"
                    else token
                    for token in argv
                ]
    if not argv:
        raise ValueError("MCP stdio command must not be empty")
    return argv


def _start_reader(
    stream: Any,
) -> queue.Queue[str | None]:
    lines: queue.Queue[str | None] = queue.Queue()

    def _pump() -> None:
        try:
            for line in iter(stream.readline, ""):
                lines.put(line)
        except (OSError, ValueError):
            lines.put(None)
            return
        lines.put(None)

    thread = threading.Thread(target=_pump, daemon=True)
    thread.start()
    return lines


def _read_response(
    lines: queue.Queue[str | None],
    request_id: int,
    method: str,
    timeout: float,
    deadline: float,
) -> dict[str, Any]:
    """Read newline-delimited JSON-RPC until the matching response arrives."""
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"Timed out after {timeout:g}s waiting for MCP '{method}' response"
            )
        try:
            line = lines.get(timeout=remaining)
        except queue.Empty as exc:
            raise TimeoutError(
                f"Timed out after {timeout:g}s waiting for MCP '{method}' response"
            ) from exc
        if line is None:
            raise RuntimeError(
                f"MCP server closed stdout before responding to '{method}'"
            )
        stripped = line.strip()
        if not stripped:
            continue
        try:
            message = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Malformed JSON-RPC response from MCP server during '{method}': "
                f"{stripped[:120]}"
            ) from exc
        if not isinstance(message, dict):
            raise ValueError(  # noqa: TRY004
                f"Malformed JSON-RPC response from MCP server during '{method}': "
                "expected a JSON object"
            )
        if message.get("id") != request_id:
            # Ignore unrelated notifications while waiting for our response.
            continue
        if message.get("jsonrpc") != "2.0":
            raise ValueError(
                f"Malformed JSON-RPC response from MCP server during '{method}': "
                f"expected \"jsonrpc\": \"2.0\", got {message.get('jsonrpc')!r}"
            )
        error = message.get("error")
        if error is not None:
            if isinstance(error, dict):
                detail = error.get("message", json.dumps(error))
                code = error.get("code")
                raise RuntimeError(
                    f"MCP '{method}' failed ({code}): {detail}"
                )
            raise RuntimeError(f"MCP '{method}' failed: {error}")
        result = message.get("result")
        if not isinstance(result, dict):
            raise ValueError(  # noqa: TRY004
                f"Malformed JSON-RPC result from MCP server during '{method}': "
                "expected an object"
            )
        return result


def _send(process: subprocess.Popen[str], payload: dict[str, Any]) -> None:
    if process.stdin is None:
        raise RuntimeError("Failed to open MCP server stdin")
    try:
        process.stdin.write(json.dumps(payload) + "\n")
        process.stdin.flush()
    except OSError as exc:
        raise RuntimeError(f"Failed to write to MCP server stdin: {exc}") from exc


def capture_mcp_stdio(
    command: str | list[str] | tuple[str, ...],
    timeout: float = _DEFAULT_TIMEOUT,
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run an MCP stdio server, perform initialize + tools/list, and return tools."""
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    argv = _split_command(command)
    process_env = os.environ.copy()
    if env:
        process_env.update({str(key): str(value) for key, value in env.items()})

    try:
        process = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            cwd=str(cwd) if cwd is not None else None,
            env=process_env,
        )
    except OSError as exc:
        raise RuntimeError(f"Failed to start MCP stdio server {argv!r}: {exc}") from exc

    lines = _start_reader(process.stdout)
    _start_reader(process.stderr)
    deadline = time.monotonic() + timeout
    try:
        _send(
            process,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": _PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "toolsonar", "version": "0.1.0"},
                },
            },
        )
        init_result = _read_response(lines, 1, "initialize", timeout, deadline)

        _send(
            process,
            {
                "jsonrpc": "2.0",
                "method": "notifications/initialized",
                "params": {},
            },
        )
        _send(
            process,
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/list",
                "params": {},
            },
        )
        tools_result = _read_response(lines, 2, "tools/list", timeout, deadline)
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=1.0)
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

    raw_tools = tools_result.get("tools")
    if not isinstance(raw_tools, list):
        raise ValueError(  # noqa: TRY004
            "Malformed tools/list result: expected a 'tools' list"
        )
    tools = [tool for tool in raw_tools if isinstance(tool, dict)]
    server_info = init_result.get("serverInfo")
    if not isinstance(server_info, dict):
        server_info = {}
    server_name = str(server_info.get("name", "mcp-stdio-server"))
    version = str(server_info.get("version", "1.0.0"))
    return {"server_name": server_name, "version": version, "tools": tools}


def read_mcp_config(file_path: str | Path) -> dict[str, Any]:
    """Capture tools/list from a local command spec JSON file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"MCP stdio spec not found: {path}")
    try:
        spec = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in MCP stdio spec {path}: {exc}") from exc
    if not isinstance(spec, dict) or not isinstance(spec.get("command"), str):
        raise ValueError(f"Not an MCP stdio command spec: {path}")  # noqa: TRY004
    args = spec.get("args", [])
    if not isinstance(args, list):
        raise ValueError(  # noqa: TRY004
            f"MCP stdio spec 'args' must be a list: {path}"
        )
    timeout = spec.get("timeout", _DEFAULT_TIMEOUT)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise ValueError(  # noqa: TRY004
            f"MCP stdio spec 'timeout' must be a number: {path}"
        )
    env = spec.get("env")
    if env is not None and not isinstance(env, dict):
        raise ValueError(
            f"MCP stdio spec 'env' must be an object: {path}"
        )
    command = [spec["command"], *(str(arg) for arg in args)]
    try:
        return capture_mcp_stdio(
            command,
            timeout=float(timeout),
            cwd=spec.get("cwd"),
            env={str(k): str(v) for k, v in env.items()} if isinstance(env, dict) else None,
        )
    except Exception as exc:
        raise RuntimeError(f"MCP stdio capture failed for {path}: {exc}") from exc
