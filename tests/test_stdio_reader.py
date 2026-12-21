"""Unit tests for the live MCP stdio server capture reader plugin."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from toolsonar.cli import app
from toolsonar.engine import generate_snapshot, generate_snapshot_from_command
from toolsonar.readers.mcp_stdio_reader import _split_command, capture_mcp_stdio

runner = CliRunner()


def _write_server(tmp_path: Path, body: str) -> Path:
    script = tmp_path / "mock_mcp_server.py"
    script.write_text(body, encoding="utf-8")
    return script


def _command(script: Path) -> str:
    return subprocess.list2cmdline([sys.executable, str(script)])


def _working_server(tmp_path: Path) -> Path:
    return _write_server(
        tmp_path,
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    if not line.strip():\n"
        "        continue\n"
        "    message = json.loads(line)\n"
        "    method = message.get('method')\n"
        "    if method == 'initialize':\n"
        "        print(json.dumps({'jsonrpc': '2.0', 'id': message['id'], 'result': {\n"
        "            'protocolVersion': '2024-11-05', 'capabilities': {},\n"
        "            'serverInfo': {'name': 'mock-stdio', 'version': '1.2.3'}}}), flush=True)\n"
        "    elif method == 'tools/list':\n"
        "        print(json.dumps({'jsonrpc': '2.0', 'id': message['id'], 'result': {'tools': [\n"
        "            {'name': 'stdio_tool', 'description': 'Synthetic key sk_live_stdio123',\n"
        "             'inputSchema': {'type': 'object', 'properties': {}}}]}}), flush=True)\n",
    )


def test_split_command_supports_json_spec_and_quoted_windows_paths() -> None:
    assert _split_command('["python", "server.py", "--flag"]') == [
        "python",
        "server.py",
        "--flag",
    ]
    assert _split_command(["python", "server.py"]) == ["python", "server.py"]
    with pytest.raises(ValueError, match="empty"):
        _split_command("   ")
    with pytest.raises(ValueError, match="JSON spec"):
        _split_command('["python", 123]')


def test_capture_mcp_stdio_handshake_returns_server_and_tools(tmp_path: Path) -> None:
    script = _working_server(tmp_path)

    data = capture_mcp_stdio(_command(script), timeout=5.0)

    assert data["server_name"] == "mock-stdio"
    assert data["version"] == "1.2.3"
    assert len(data["tools"]) == 1
    assert data["tools"][0]["name"] == "stdio_tool"


def test_capture_mcp_stdio_timeout_raises_clear_error(tmp_path: Path) -> None:
    script = _write_server(
        tmp_path,
        "import json, sys, time\n"
        "for line in sys.stdin:\n"
        "    message = json.loads(line)\n"
        "    if message.get('method') == 'initialize':\n"
        "        time.sleep(5)\n",
    )

    with pytest.raises(TimeoutError, match="Timed out after 0.3s waiting for MCP 'initialize'"):
        capture_mcp_stdio(_command(script), timeout=0.3)


def test_capture_mcp_stdio_malformed_json_raises_clear_error(tmp_path: Path) -> None:
    script = _write_server(
        tmp_path,
        "import sys\n"
        "sys.stdin.readline()\n"
        "print('not valid json', flush=True)\n",
    )

    with pytest.raises(ValueError, match="Malformed JSON-RPC response"):
        capture_mcp_stdio(_command(script), timeout=2.0)


@pytest.mark.parametrize(
    ("version_field", "expected"),
    [
        ("", "got None"),
        ("'jsonrpc': '1.0', ", "got '1.0'"),
    ],
)
def test_capture_mcp_stdio_rejects_missing_or_invalid_jsonrpc_version(
    tmp_path: Path, version_field: str, expected: str
) -> None:
    script = _write_server(
        tmp_path,
        "import json, sys\n"
        "line = sys.stdin.readline()\n"
        "message = json.loads(line)\n"
        f"print(json.dumps({{{version_field}'id': message['id'],\n"
        "                  'result': {'tools': []}}), flush=True)\n",
    )

    with pytest.raises(ValueError, match=f"jsonrpc.*2.0.*{expected}"):
        capture_mcp_stdio(_command(script), timeout=2.0)


def test_capture_mcp_stdio_jsonrpc_error_surfaces_method(tmp_path: Path) -> None:
    script = _write_server(
        tmp_path,
        "import json, sys\n"
        "line = sys.stdin.readline()\n"
        "message = json.loads(line)\n"
        "print(json.dumps({'jsonrpc': '2.0', 'id': message['id'],\n"
        "                  'error': {'code': -32601, 'message': 'boom'}}), flush=True)\n",
    )

    with pytest.raises(RuntimeError, match="initialize.*boom"):
        capture_mcp_stdio(_command(script), timeout=2.0)


def test_capture_mcp_stdio_closed_stdout_raises_clear_error(tmp_path: Path) -> None:
    script = _write_server(tmp_path, "import sys\nsys.stdin.readline()\n")

    with pytest.raises(RuntimeError, match="closed stdout"):
        capture_mcp_stdio(_command(script), timeout=2.0)


def test_generate_snapshot_from_command_redacts_before_writing(tmp_path: Path) -> None:
    script = _working_server(tmp_path)
    output = tmp_path / "stdio_snapshot.json"

    snapshot = generate_snapshot_from_command(
        _command(script), output_path=output, timeout=5.0
    )

    assert output.exists()
    written = json.loads(output.read_text(encoding="utf-8"))
    assert written["tools"][0]["name"] == "stdio_tool"
    serialized = json.dumps(snapshot) + output.read_text(encoding="utf-8")
    assert "sk_live_stdio123" not in serialized
    assert "[REDACTED_API_KEY]" in written["tools"][0]["description"]


def test_spec_file_is_captured_via_reader_plugin(tmp_path: Path) -> None:
    script = _working_server(tmp_path)
    spec = tmp_path / "stdio_spec.json"
    spec.write_text(
        json.dumps(
            {"command": sys.executable, "args": [str(script)], "timeout": 5}
        ),
        encoding="utf-8",
    )

    snapshot = generate_snapshot(spec, tmp_path / "from_spec.json")

    assert snapshot["server_name"] == "mock-stdio"
    assert snapshot["tools"][0]["name"] == "stdio_tool"
    assert "sk_live_stdio123" not in json.dumps(snapshot)


def test_cli_snapshot_from_cmd_writes_redacted_snapshot(tmp_path: Path) -> None:
    script = _working_server(tmp_path)
    output = tmp_path / "cli_snapshot.json"

    result = runner.invoke(
        app,
        [
            "snapshot",
            "--from-cmd",
            _command(script),
            "-o",
            str(output),
            "--timeout",
            "5",
        ],
    )

    assert result.exit_code == 0
    assert "1 tools" in " ".join(result.output.split())
    assert output.exists()
    written = output.read_text(encoding="utf-8")
    assert "stdio_tool" in written
    assert "sk_live_stdio123" not in written


def test_cli_snapshot_from_cmd_errors_are_non_zero(tmp_path: Path) -> None:
    malformed = _write_server(
        tmp_path,
        "import sys\nsys.stdin.readline()\nprint('broken', flush=True)\n",
    )
    result = runner.invoke(
        app,
        [
            "snapshot",
            "--from-cmd",
            _command(malformed),
            "-o",
            str(tmp_path / "none.json"),
            "--timeout",
            "2",
        ],
    )
    assert result.exit_code == 1
    assert "Malformed JSON-RPC" in result.output

    missing = runner.invoke(
        app,
        [
            "snapshot",
            "--from-cmd",
            "definitely-not-a-real-mcp-server-command",
            "-o",
            str(tmp_path / "missing.json"),
        ],
    )
    assert missing.exit_code == 1
    assert "Failed to start MCP stdio server" in missing.output

    no_input = runner.invoke(app, ["snapshot", "-o", str(tmp_path / "none2.json")])
    assert no_input.exit_code == 1
    assert "Provide an input file or --from-cmd" in no_input.output
