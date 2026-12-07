"""Tests for the agent-facing surface.

The tool's value to a harness is entirely defined by these contracts:

* the plan phase is fast, read-only, and returns *actionable* risks,
* the run phase can be backgrounded and polled,
* the result phase is bounded, so a large run cannot evict a context window,
* the MCP server answers the subset of JSON-RPC every harness uses,
* the skill renderers emit a file for each harness, each naming the right path.

If any of these regress, the tool still works from a shell but stops working
from inside an agent — which is the whole point.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from rsi_bio.harness import skills
from rsi_bio.harness.mcp_server import TOOLS, handle
from rsi_bio.harness.protocol import (Settings, rsi_capabilities, rsi_plan,
                                      rsi_result, rsi_status)


@pytest.fixture()
def bbbp() -> Path:
    p = Path("data/raw/BBBP.csv")
    if not p.exists():
        pytest.skip("BBBP not downloaded; run `rsi-bio fetch --all`")
    return p


def test_capabilities_are_self_describing():
    c = rsi_capabilities()
    assert c["tool"] == "rsi-bio"
    assert "molecular" in c["task_kinds"]
    assert c["requires_api_key"] is False
    assert c["requires_network"] is False
    assert set(c["phases"]) == {"plan", "run", "status", "result"}


def test_plan_infers_a_molecular_scaffold_task(bbbp):
    p = rsi_plan(bbbp)
    assert p["ok"] is True
    assert p["assessment"]["kind"] == "molecular"
    assert p["assessment"]["split"] == "scaffold"
    assert p["assessment"]["target"] == "p_np"
    assert p["feasibility"]["baselines"]["domain_prior"] > 0.5
    assert any("novel chemical series" in q for q in p["questions"])


def test_plan_is_cheap(bbbp):
    t0 = time.perf_counter()
    rsi_plan(bbbp)
    assert time.perf_counter() - t0 < 60, "plan phase must stay interactive"


def test_plan_reports_risks_for_small_data(tmp_path):
    import csv

    p = tmp_path / "tiny.csv"
    with p.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["a", "b", "label"])
        for i in range(40):
            w.writerow([i % 7, i % 5, i % 2])
    out = rsi_plan(p)
    assert out["ok"] is True
    assert any("rows" in r or "n=" in r for r in out["risks"])


def test_status_reports_unknown_for_missing_run(tmp_path):
    s = rsi_status(str(tmp_path / "nope"))
    assert s["state"] in ("unknown", "starting")


def test_result_reports_error_without_a_receipt(tmp_path):
    r = rsi_result(str(tmp_path / "nope"))
    assert r["ok"] is False
    assert "next" in r


def test_settings_roundtrip(tmp_path):
    p = tmp_path / "settings.json"
    p.write_text(json.dumps({"max_output_chars": 1234,
                             "default_generations": 7}))
    s = Settings.load(p)
    assert s.max_output_chars == 1234
    assert s.default_generations == 7
    # unknown keys and malformed files must fall back, never crash
    p.write_text("not json")
    assert Settings.load(p).default_generations == 40


# ---------------------------------------------------------------- MCP

def test_mcp_initialize_and_tools_list():
    r = handle({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"protocolVersion": "2024-11-05"}})
    assert r["result"]["serverInfo"]["name"] == "rsi-bio"
    r = handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = {t["name"] for t in r["result"]["tools"]}
    assert {"rsi_plan", "rsi_run", "rsi_status", "rsi_result"} <= names


def test_mcp_notification_gets_no_reply():
    assert handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None


def test_mcp_unknown_method_is_a_protocol_error():
    r = handle({"jsonrpc": "2.0", "id": 9, "method": "nope"})
    assert r["error"]["code"] == -32601


def test_mcp_tool_call_is_bounded():
    r = handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": {"name": "rsi_capabilities", "arguments": {}}})
    text = r["result"]["content"][0]["text"]
    assert len(text) <= Settings().max_output_chars + 200


def test_mcp_bad_arguments_do_not_crash_the_server():
    r = handle({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                "params": {"name": "rsi_plan", "arguments": {"nonsense": 1}}})
    assert r["result"]["isError"] is True


def test_every_declared_tool_has_a_schema():
    for t in TOOLS:
        assert t["inputSchema"]["type"] == "object"
        assert t["description"]
        assert t["name"].startswith("rsi_")


# ---------------------------------------------------------------- skills

@pytest.mark.parametrize("harness,expected", [
    ("claude-code", ".claude/skills/rsi-bio/SKILL.md"),
    ("agents-md", "AGENTS.md"),
    ("cursor", ".cursor/rules/rsi-bio.mdc"),
    ("codex", "AGENTS.md"),
    ("gemini", "GEMINI.md"),
    ("cline", ".clinerules/rsi-bio.md"),
    ("aider", "CONVENTIONS.md"),
    ("openhands", ".openhands/microagents/rsi-bio.md"),
])
def test_skill_renderer_covers_each_harness(harness, expected):
    assert skills.HARNESS_WRAPPERS[harness]["path"] == expected
    text = skills.render(harness)
    assert "rsi_plan" in text and "rsi_run" in text
    assert "vetoes" in text, "instructions must tell the agent to check vetoes"
    assert len(text) > 800, "instructions too thin to be useful"


def test_skill_unknown_harness_fails_loudly():
    with pytest.raises(SystemExit):
        skills.render("not-a-harness")


def test_mcp_config_shape():
    cfg = skills.mcp_config("cursor")
    assert "mcpServers" in cfg
    assert cfg["mcpServers"]["rsi-bio"]["args"][-1] == "mcp"
