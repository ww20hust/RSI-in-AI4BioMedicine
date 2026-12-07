"""Model Context Protocol server.

Exposes the protocol functions in :mod:`rsi_bio.harness.protocol` as MCP tools so
any MCP-capable harness (Claude Code, Cursor, Codex, Cline, Windsurf, Continue,
OpenHands, Gemini CLI) can drive the tool without a shell.

Design constraints
------------------
* **Zero required dependency.** The MCP Python SDK is optional. If it is absent
  the server still runs a minimal line-delimited JSON-RPC loop over stdio, which
  is enough for the ``tools/list`` + ``tools/call`` subset every harness uses.
  A tool that cannot start because a package is missing is not a tool.
* **Bounded outputs.** Every result is clipped to ``max_output_chars`` so a large
  run summary cannot evict a conversation's context.
* **Long runs are non-blocking.** ``rsi_run`` starts a background process and
  returns a pid; the harness polls ``rsi_status``. A 20-minute tool call breaks
  most harness turns.

Run with::

    python -m rsi_bio.cli mcp
    # or in an MCP config:
    {"command": "python", "args": ["-m", "rsi_bio.cli", "mcp"]}
"""

from __future__ import annotations

import json
import sys
import traceback
from typing import Any, Callable

TOOLS: list[dict[str, Any]] = [
    {
        "name": "rsi_eval",
        "description": (
            "Score ONE candidate genome on a dataset, in ~1 s. Use this to drive "
            "self-improvement yourself: propose a candidate, score it, read the "
            "feedback and next_moves, then propose the next one. No API key, no "
            "background process. Returns {score, metric, delta_vs_baseline, "
            "feedback, next_moves}. An empty candidate ({}) means the domain prior."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "candidate": {"type": "object",
                              "description": "genome dict; {} for the domain prior"},
                "data": {"type": "string"},
                "target": {"type": "string"},
                "metric": {"type": "string"},
                "split": {"type": "string"},
                "exclude": {"type": "array", "items": {"type": "string"},
                            "description": "columns to drop first; the report names any that restate the label"},
            },
            "required": ["data"],
        },
    },
    {
        "name": "rsi_proposals",
        "description": (
            "Score the single-axis variants an expert would try first and return "
            "them ranked. A starting point that costs k evaluations; usually the "
            "fastest way to begin."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "data": {"type": "string"},
                "target": {"type": "string"},
                "k": {"type": "integer", "default": 6},
                "exclude": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["data"],
        },
    },
    {
        "name": "rsi_plan",
        "description": (
            "Assess a biomedical dataset before spending compute. Returns the "
            "inferred task (kind, metric, split), a baseline score, concrete risks "
            "(leakage, imbalance, small n), the scientific questions a human should "
            "answer, and the exact command to run. Fast and read-only."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "data": {"type": "string", "description": "path to a CSV"},
                "target": {"type": "string", "description": "label column (inferred if omitted)"},
                "question": {"type": "string", "description": "the scientific question"},
            },
            "required": ["data"],
        },
    },
    {
        "name": "rsi_run",
        "description": (
            "Run recursive self-improvement on a dataset: mutate the modelling "
            "pipeline, execute each candidate, and promote it only through a "
            "statistical gate. Starts in the background by default and returns a "
            "pid; poll with rsi_status."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "data": {"type": "string"},
                "target": {"type": "string"},
                "generations": {"type": "integer", "default": 40},
                "run_dir": {"type": "string"},
                "metric": {"type": "string"},
                "split": {"type": "string", "enum": ["random", "scaffold", "cluster"]},
                "background": {"type": "boolean", "default": True},
            },
            "required": ["data"],
        },
    },
    {
        "name": "rsi_status",
        "description": "Check a running RSI job. Cheap; safe to poll.",
        "inputSchema": {
            "type": "object",
            "properties": {"run_dir": {"type": "string"}},
            "required": ["run_dir"],
        },
    },
    {
        "name": "rsi_wait",
        "description": (
            "Block up to timeout_s (default 45, under any harness tool timeout) "
            "waiting for a run, then return its state. Use instead of polling."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_dir": {"type": "string"},
                "timeout_s": {"type": "number", "default": 45},
            },
            "required": ["run_dir"],
        },
    },
    {
        "name": "rsi_result",
        "description": (
            "Read the result of a finished run: scores, accepted changes, leakage "
            "audits, and any vetoes. Bounded to fit a context window; the full "
            "markdown report path is included."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_dir": {"type": "string"},
                "include_markdown": {"type": "boolean", "default": False},
            },
            "required": ["run_dir"],
        },
    },
    {
        "name": "rsi_capabilities",
        "description": "What this tool can do: task kinds, metrics, splits, suites.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
    from . import protocol

    from . import eval_api

    table: dict[str, Callable[..., dict[str, Any]]] = {
        "rsi_eval": eval_api.rsi_eval,
        "rsi_proposals": eval_api.rsi_proposals,
        "rsi_plan": protocol.rsi_plan,
        "rsi_run": protocol.rsi_run,
        "rsi_status": protocol.rsi_status,
        "rsi_wait": protocol.rsi_wait,
        "rsi_result": protocol.rsi_result,
        "rsi_capabilities": protocol.rsi_capabilities,
    }
    fn = table.get(name)
    if fn is None:
        return {"ok": False, "error": f"unknown tool {name!r}"}
    try:
        return fn(**args)
    except TypeError as exc:
        return {"ok": False, "error": f"bad arguments: {exc}"}
    except Exception as exc:  # noqa: BLE001 - a tool must never crash the server
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-1200:]}


def handle(request: dict[str, Any]) -> dict[str, Any] | None:
    """One JSON-RPC request -> one response (or None for notifications)."""
    method = request.get("method")
    rid = request.get("id")
    params = request.get("params") or {}

    if rid is None:  # notification: never reply
        return None

    if method == "initialize":
        return {"jsonrpc": "2.0", "id": rid, "result": {
            "protocolVersion": params.get("protocolVersion", "2024-11-05"),
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "rsi-bio", "version": "0.2.0"},
        }}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": rid, "result": {"tools": TOOLS}}
    if method == "tools/call":
        name = params.get("name", "")
        args = params.get("arguments") or {}
        payload = _dispatch(name, args)
        from .protocol import Settings, _clip

        text = _clip(json.dumps(payload, indent=1, default=str),
                     Settings.load().max_output_chars)
        return {"jsonrpc": "2.0", "id": rid, "result": {
            "content": [{"type": "text", "text": text}],
            "isError": not payload.get("ok", True),
        }}
    if method in ("resources/list", "prompts/list"):
        return {"jsonrpc": "2.0", "id": rid, "result": {"resources": [], "prompts": []}}
    if method == "ping":
        return {"jsonrpc": "2.0", "id": rid, "result": {}}
    return {"jsonrpc": "2.0", "id": rid,
            "error": {"code": -32601, "message": f"method not found: {method}"}}


def serve() -> int:
    """Minimal stdio JSON-RPC loop (Content-Length framed, MCP-conformant)."""
    inp = sys.stdin.buffer
    out = sys.stdout.buffer

    def send(obj: dict[str, Any]) -> None:
        body = json.dumps(obj).encode()
        out.write(b"Content-Length: %d\r\n\r\n" % len(body))
        out.write(body)
        out.flush()

    try:
        while True:
            header = b""
            while b"\r\n\r\n" not in header:
                chunk = inp.readline()
                if not chunk:
                    return 0
                header += chunk
            length = 0
            for line in header.split(b"\r\n"):
                if line.lower().startswith(b"content-length:"):
                    length = int(line.split(b":")[1].strip())
            if length <= 0:
                continue
            body = b""
            while len(body) < length:
                chunk = inp.read(length - len(body))
                if not chunk:
                    return 0
                body += chunk
            try:
                req = json.loads(body)
            except json.JSONDecodeError:
                continue
            resp = handle(req if isinstance(req, dict) else {})
            if resp is not None:
                send(resp)
    except (KeyboardInterrupt, BrokenPipeError):
        return 0


if __name__ == "__main__":
    raise SystemExit(serve())
