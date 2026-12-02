"""Tests für Agent-Parser, Workspace-Sandbox, Berechtigungen und ReAct-Loop."""

from pathlib import Path

import pytest

from tlv_ai.agent import (
    AgentEngine,
    ModelRuntime,
    PermissionGuard,
    ToolRegistry,
    build_system_prompt,
    compact_tool_instructions,
    parse_assistant_output,
)
from tlv_ai.core.config import ConfigManager, DEFAULT_SYSTEM_PROMPT, PermissionPolicy
from tlv_ai.data.corpora import _generate_agent_tool_sft
from tlv_ai.inference.generator import GenerationChunk
from tlv_ai.rag import RAGStore
from tlv_ai.storage.db import Database
from tlv_ai.tokenizer import TLVTokenizer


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


def test_unified_compact_agent_prompt_and_sft_generator(tmp_path: Path) -> None:
    compact = compact_tool_instructions()
    expected_agent_sys = build_system_prompt("agent", DEFAULT_SYSTEM_PROMPT)
    assert build_system_prompt("chat", DEFAULT_SYSTEM_PROMPT) == DEFAULT_SYSTEM_PROMPT
    assert compact in expected_agent_sys

    tok_v2 = Path(__file__).resolve().parents[1] / "data" / "tokenizers" / "tlv_v2_8k.json"
    if tok_v2.exists():
        tok = TLVTokenizer.load(tok_v2)
        assert len(tok.encode(compact)) < 250
        assert len(tok.encode(expected_agent_sys)) < 250

    # Prüfe, dass AgentEngine exakt build_system_prompt('agent') nutzt
    prompts_seen: list[str] = []

    class _CaptureGen:
        def stream(self, prompt: str, **kwargs):
            prompts_seen.append(prompt)
            yield GenerationChunk(token_id=1, text="Direkte Antwort", finished=True)

    cfg_mgr = ConfigManager(root=tmp_path)
    db = Database(cfg_mgr.config.db_path)
    rag = RAGStore(db)
    engine = AgentEngine(runtime=ModelRuntime(db, cfg_mgr), db=db, rag=rag, config_manager=cfg_mgr)
    conv = db.create_conversation(title="Prompt-Check", mode="agent")
    engine.run_turn(
        conversation_id=conv["id"],
        user_message="Welche Ordner gibt es?",
        mode="agent",
        use_rag=False,
        generator_override=_CaptureGen(),
    )
    assert prompts_seen and expected_agent_sys in prompts_seen[0]

    # Prüfe den echten Workspace-SFT-Generator
    samples = _generate_agent_tool_sft(max_samples=500)
    assert len(samples) >= 400
    assert all(s["messages"][0]["role"] == "system" and s["messages"][0]["content"] == expected_agent_sys for s in samples)
    has_tool = any(any(m.get("tool_call") for m in s["messages"]) for s in samples)
    has_no_tool = any(all(not m.get("tool_call") for m in s["messages"]) for s in samples)
    has_rejected = any(any(m.get("role") == "tool" and '"ok": false' in m.get("content", "").lower() for m in s["messages"]) for s in samples)
    assert has_tool and has_no_tool and has_rejected


def test_parse_unclosed_think_block() -> None:
    parsed = parse_assistant_output("<|think|>\nIch überlege noch")
    assert parsed.thought == "Ich überlege noch"
    assert parsed.content == ""


def test_effort_medium_prefills_think_and_streams_thinking(tmp_path: Path) -> None:
    """Medium/High: Prompt endet im offenen Denkblock, Denkphase kommt als 'thinking'-Events."""
    from tlv_ai.inference.effort import EFFORT_PROFILES, THINK_PREFIX

    seen: dict = {}

    class _ThinkGen:
        def stream(self, prompt: str, **kwargs):
            seen["prompt"] = prompt
            seen["kwargs"] = kwargs
            for part in ("Erst ", "überlegen.", "<|/think|>", "\nDie ", "Antwort."):
                yield GenerationChunk(token_id=1, text=part)
            yield GenerationChunk(token_id=-1, text="", finished=True)

    cfg_mgr = ConfigManager(root=tmp_path)
    db = Database(cfg_mgr.config.db_path)
    engine = AgentEngine(runtime=ModelRuntime(db, cfg_mgr), db=db, rag=RAGStore(db), config_manager=cfg_mgr)
    conv = db.create_conversation(title="Effort", mode="chat")
    events: list[dict] = []
    msg = engine.run_turn(
        conversation_id=conv["id"],
        user_message="Warum ist der Himmel blau?",
        mode="chat",
        use_rag=False,
        effort="medium",
        on_event=events.append,
        generator_override=_ThinkGen(),
    )
    assert seen["prompt"].endswith("<|assistant|>\n" + THINK_PREFIX)
    assert seen["kwargs"]["think"] == EFFORT_PROFILES["medium"].think
    assert seen["kwargs"]["min_new_tokens"] == EFFORT_PROFILES["medium"].min_answer_tokens
    assert seen["kwargs"]["sampling"].max_new_tokens > cfg_mgr.config.sampling.max_new_tokens
    thinking = "".join(e["text"] for e in events if e["type"] == "thinking")
    tokens = "".join(e["text"] for e in events if e["type"] == "token")
    assert thinking == "Erst überlegen."
    assert tokens == "Die Antwort."
    assert msg["thought"] == "Erst überlegen."
    assert msg["content"] == "Die Antwort."

    # Low (Standard aus der Config) bleibt beim bisherigen Verhalten
    engine.run_turn(
        conversation_id=conv["id"],
        user_message="Und jetzt kurz?",
        mode="chat",
        use_rag=False,
        generator_override=_ThinkGen(),
    )
    assert not seen["prompt"].endswith(THINK_PREFIX)
    assert "think" not in seen["kwargs"]
    assert seen["kwargs"]["sampling"] == cfg_mgr.config.sampling
