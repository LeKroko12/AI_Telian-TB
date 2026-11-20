"""Tests für Agent-Parser, Workspace-Sandbox, Berechtigungen und ReAct-Loop."""

from pathlib import Path

import pytest

from tlv_ai.agent import AgentEngine, ModelRuntime, PermissionGuard, ToolRegistry, parse_assistant_output
from tlv_ai.core.config import ConfigManager, PermissionPolicy
from tlv_ai.inference.generator import GenerationChunk
from tlv_ai.rag import RAGStore
from tlv_ai.storage.db import Database


class _ScriptedGenerator:
    """Deterministischer Mock-Generator für Agent-ReAct-Tests."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self._idx = 0

    def stream(self, prompt: str, **kwargs):
        text = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        yield GenerationChunk(token_id=1, text=text, finished=True)


def test_parse_think_and_tool_call() -> None:
    raw = (
        "<|think|>Ich lese zuerst die Datei.<|/think|>\n"
        '<|tool_call|>{"name": "read_file", "arguments": {"path": "demo.txt"}}<|/tool_call|>\n'
    )
    parsed = parse_assistant_output(raw)
    assert parsed.thought == "Ich lese zuerst die Datei."
    assert parsed.tool_call == {"name": "read_file", "arguments": {"path": "demo.txt"}}


def test_sandbox_blocks_path_traversal(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP SECRET", encoding="utf-8")

    guard = PermissionGuard(PermissionPolicy(sandbox_strict=True), ws)
    with pytest.raises(PermissionError):
        guard.resolve_safe_path("../secret.txt")
    with pytest.raises(PermissionError):
        guard.resolve_safe_path(str(secret))


def test_agent_react_loop_and_approval_control(tmp_path: Path) -> None:
    cfg_mgr = ConfigManager(root=tmp_path)
    cfg_mgr.update({"workspace_dir": str(tmp_path), "permissions": {"read": "allow", "write": "ask", "shell": "deny"}})
    db = Database(cfg_mgr.config.db_path)
    rag = RAGStore(db)
    runtime = ModelRuntime(db, cfg_mgr)
    engine = AgentEngine(runtime=runtime, db=db, rag=rag, config_manager=cfg_mgr)

    (tmp_path / "hello.txt").write_text("Zeile 1: Hallo AI_LM_TLV\n", encoding="utf-8")
    conv = db.create_conversation(title="Agent-Test", mode="agent")

    # 1. Agent liest Datei (allow) -> will schreiben (ask -> abgelehnt) -> gibt finale Antwort
    scripted = _ScriptedGenerator(
        [
            '<|think|>Lese hello.txt<|/think|><|tool_call|>{"name": "read_file", "arguments": {"path": "hello.txt"}}<|/tool_call|>',
            '<|tool_call|>{"name": "write_file", "arguments": {"path": "neu.txt", "content": "test"}}<|/tool_call|>',
            "Ich habe hello.txt gelesen, aber das Schreiben wurde abgelehnt.",
        ]
    )
    approvals_requested: list[str] = []

    def deny_all(req) -> bool:
        approvals_requested.append(req.name)
        return False

    msg = engine.run_turn(
        conversation_id=conv["id"],
        user_message="Lies hello.txt und erstelle neu.txt",
        mode="agent",
        use_rag=False,
        approval_callback=deny_all,
        generator_override=scripted,
    )
    assert approvals_requested == ["write_file"]
    assert not (tmp_path / "neu.txt").exists()
    assert len(msg["tool_events"]) == 2
    assert msg["tool_events"][0]["ok"] is True
    assert msg["tool_events"][1]["ok"] is False

    # 2. Im Chat-Modus werden gar keine Tools ausgeführt
    chat_gen = _ScriptedGenerator(
        ['<|tool_call|>{"name": "write_file", "arguments": {"path": "x.txt", "content": "nope"}}<|/tool_call|>Reine Antwort']
    )
    msg_chat = engine.run_turn(
        conversation_id=conv["id"],
        user_message="Nur chatten",
        mode="chat",
        use_rag=False,
        generator_override=chat_gen,
    )
    assert msg_chat["tool_events"] == []
    assert not (tmp_path / "x.txt").exists()
