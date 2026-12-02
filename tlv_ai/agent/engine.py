"""Chat- & Agent-Engine mit ReAct Tool-Calling-Schleife, RAG-Kontext und ModelRuntime."""

from __future__ import annotations

import json
import re
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch

from tlv_ai.agent.permissions import PermissionGuard
from tlv_ai.agent.prompts import build_system_prompt
from tlv_ai.agent.tools import ToolRegistry, ToolRequest
from tlv_ai.core.config import ConfigManager, SamplingConfig
from tlv_ai.inference.effort import THINK_PREFIX, effort_sampling, get_effort
from tlv_ai.inference.generator import TextGenerator
from tlv_ai.inference.quantize import load_quantized_int8
from tlv_ai.model.transformer import TLVTransformer
from tlv_ai.rag.store import RAGStore
from tlv_ai.storage.db import Database
from tlv_ai.tokenizer.bpe import TLVTokenizer
from tlv_ai.tokenizer.special_tokens import format_chat_prompt

_THINK_RE = re.compile(r"<\|think\|>(.*?)<\|/think\|>", re.DOTALL)
_TOOL_RE = re.compile(r"<\|tool_call\|>(.*?)<\|/tool_call\|>", re.DOTALL)
_THINK_START = "<|think|>"
_THINK_END = "<|/think|>"


@dataclass
class ParsedAssistantOutput:
    thought: str | None = None
    tool_call: dict[str, Any] | None = None
    content: str = ""
    raw: str = ""


def parse_assistant_output(raw_text: str) -> ParsedAssistantOutput:
    """Extrahiert <|think|>, <|tool_call|> JSON (fehlertolerant) und den sichtbaren Text."""
    thought: str | None = None
    tool_call: dict[str, Any] | None = None
    cleaned = raw_text

    m_think = _THINK_RE.search(cleaned)
    if m_think:
        thought = m_think.group(1).strip()
        cleaned = _THINK_RE.sub("", cleaned)
    elif _THINK_START in cleaned:
        # Nicht geschlossener Denkblock (z. B. abgebrochen): alles danach ist Gedankengang
        before, _, rest = cleaned.partition(_THINK_START)
        thought = rest.replace(_THINK_END, "").strip() or None
        cleaned = before

    m_tool = _TOOL_RE.search(cleaned)
    if m_tool:
        payload = m_tool.group(1).strip()
        cleaned = _TOOL_RE.sub("", cleaned)
        try:
            parsed = json.loads(payload)
            if isinstance(parsed, dict) and "name" in parsed:
                parsed.setdefault("arguments", {})
                tool_call = parsed
        except json.JSONDecodeError:
            # Fehlertolerante JSON-Extraktion zwischen { und }
            start = payload.find("{")
            end = payload.rfind("}")
            if start != -1 and end > start:
                try:
                    parsed = json.loads(payload[start : end + 1])
                    if isinstance(parsed, dict) and "name" in parsed:
                        parsed.setdefault("arguments", {})
                        tool_call = parsed
                except json.JSONDecodeError:
                    pass

    # Übrig gebliebene Kontroll-Tags aufräumen
    for tag in ("<|end|>", "<|eos|>", "<|bos|>", "<|assistant|>"):
        cleaned = cleaned.replace(tag, "")

    return ParsedAssistantOutput(
        thought=thought,
        tool_call=tool_call,
        content=cleaned.strip(),
        raw=raw_text,
    )


class ModelRuntime:
    """Thread-sicherer Loader/Cache für das aktuell aktive lokale Modell + Tokenizer."""

    def __init__(self, db: Database, config_manager: ConfigManager) -> None:
        self.db = db
        self.config_manager = config_manager
        self._lock = threading.RLock()
        self.checkpoint_id: str | None = None
        self.model: TLVTransformer | None = None
        self.tokenizer: TLVTokenizer | None = None
        self.device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def unload(self) -> None:
        with self._lock:
            self.model = None
            self.tokenizer = None
            self.checkpoint_id = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def load_checkpoint(self, checkpoint_id: str) -> dict[str, Any]:
        with self._lock:
            ckpt = self.db.get_checkpoint(checkpoint_id)
            if not ckpt:
                raise ValueError(f"Checkpoint '{checkpoint_id}' nicht gefunden.")
            if self.checkpoint_id == checkpoint_id and self.model is not None and self.tokenizer is not None:
                return ckpt

            self.unload()
            ckpt_dir = Path(ckpt["path"])
            tok_path = Path(ckpt["tokenizer_path"])
            if not tok_path.exists():
                tok_path = ckpt_dir / "tokenizer.json"
            self.tokenizer = TLVTokenizer.load(tok_path)

            if (ckpt_dir / "model_int8.safetensors").exists():
                self.model = load_quantized_int8(ckpt_dir, device=self.device)
            else:
                dtype = torch.bfloat16 if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
                self.model = TLVTransformer.load_pretrained(ckpt_dir, device=self.device, dtype=dtype)

            self.model.eval()
            self.checkpoint_id = checkpoint_id
            # Den unter „Daten & Tokenizer“ gewählten Tokenizer nicht mit der Kopie im Checkpoint-Ordner überschreiben
            patch: dict[str, Any] = {"active_checkpoint_id": checkpoint_id}
            cur_tok = self.config_manager.config.active_tokenizer_path
            if not cur_tok or not Path(cur_tok).exists():
                patch["active_tokenizer_path"] = str(tok_path)
            self.config_manager.update(patch)
            return ckpt

    def ensure_loaded(self, checkpoint_id: str | None = None) -> tuple[TLVTransformer, TLVTokenizer]:
        with self._lock:
            target = checkpoint_id or self.checkpoint_id or self.config_manager.config.active_checkpoint_id
            if not target:
                ckpts = self.db.list_checkpoints()
                if not ckpts:
                    raise RuntimeError(
                        "Noch kein trainierter Checkpoint vorhanden. Starte zuerst Pre-Training im Training Studio oder per `tlv train pretrain`."
                    )
                target = ckpts[0]["id"]
            if self.checkpoint_id != target or self.model is None or self.tokenizer is None:
                self.load_checkpoint(target)
            assert self.model is not None and self.tokenizer is not None
            return self.model, self.tokenizer

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "loaded": self.model is not None,
                "checkpoint_id": self.checkpoint_id,
                "device": str(self.device),
                "param_count": self.model.count_parameters() if self.model is not None else 0,
                "vocab_size": self.tokenizer.vocab_size if self.tokenizer is not None else 0,
            }


EventCallback = Callable[[dict[str, Any]], None]
ApprovalCallback = Callable[[ToolRequest], bool]


class AgentEngine:
    """Orchestriert Chat-Modus, Agent-ReAct-Schleife, RAG-Retrieval und Tool-Freigaben."""

    def __init__(
        self,
        *,
        runtime: ModelRuntime,
        db: Database,
        rag: RAGStore,
        config_manager: ConfigManager,
    ) -> None:
        self.runtime = runtime
        self.db = db
        self.rag = rag
        self.config_manager = config_manager

    def _build_registry(self, workspace_override: Path | None = None) -> tuple[PermissionGuard, ToolRegistry]:
        cfg = self.config_manager.config
        ws = (workspace_override or cfg.workspace_path).resolve()
        guard = PermissionGuard(cfg.permissions, ws)
        return guard, ToolRegistry(guard, self.db, self.rag)

    def _handle_direct_command(
        self,
        text: str,
        *,
        registry: ToolRegistry,
        guard: PermissionGuard,
        approval_callback: ApprovalCallback | None,
    ) -> tuple[str, list[dict[str, Any]]] | None:
        """Deterministische direkte Werkzeuge per Slash-Command (/rag, /read, /ls, /grep)."""
        stripped = text.strip()
        if not stripped.startswith("/"):
            return None
        parts = stripped.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        mapping = {
            "/rag": ("rag_search", {"query": arg or "AI_LM_TLV", "top_k": 5}),
            "/read": ("read_file", {"path": arg or "pyproject.toml", "start_line": 1, "end_line": 120}),
            "/ls": ("list_dir", {"path": arg or "."}),
            "/grep": ("grep_code", {"pattern": arg or "def "}),
        }
        if cmd not in mapping:
            return None

        tool_name, tool_args = mapping[cmd]
        call_id = str(uuid.uuid4())[:8]
        req = registry.build_preview(call_id, tool_name, tool_args)
        decision = guard.check_category(req.category)
        if decision.action == "deny":
            return f"Tool '{tool_name}' ist durch deine Berechtigungen blockiert.", []
        if decision.action == "ask" and approval_callback is not None and not approval_callback(req):
            return f"Ausführung von '{tool_name}' vom Nutzer abgelehnt.", []

        res = registry.execute(req)
        event = {
            "call_id": call_id,
            "name": tool_name,
            "arguments": tool_args,
            "ok": res.ok,
            "output": res.output,
            "error": res.error,
        }
        pretty = json.dumps(res.output if res.ok else {"error": res.error}, indent=2, ensure_ascii=False)
        return f"Ergebnis von `{tool_name}`:\n```json\n{pretty}\n```", [event]

    def run_turn(
        self,
        *,
        conversation_id: str,
        user_message: str,
        mode: str | None = None,
        use_rag: bool | None = None,
        rag_collection: str | None = None,
        checkpoint_id: str | None = None,
        sampling: SamplingConfig | None = None,
        effort: str | None = None,
        workspace_override: Path | None = None,
        on_event: EventCallback | None = None,
        approval_callback: ApprovalCallback | None = None,
        cancel_event: threading.Event | None = None,
        generator_override: Any | None = None,
    ) -> dict[str, Any]:
        cfg = self.config_manager.config
        active_mode = mode or cfg.default_mode
        rag_on = cfg.rag_enabled if use_rag is None else use_rag
        effort_prof = get_effort(effort or cfg.effort)
        samp = effort_sampling(sampling or cfg.sampling, effort_prof.level)
        emit = on_event or (lambda _: None)

        guard, registry = self._build_registry(workspace_override)

        # Nutzer-Nachricht speichern
        self.db.add_message(conversation_id=conversation_id, role="user", content=user_message)

        # Direkte Slash-Commands (/rag, /read, /ls, /grep) funktionieren auch ohne Modell
        direct = self._handle_direct_command(
            user_message, registry=registry, guard=guard, approval_callback=approval_callback
        )
        if direct is not None:
            reply_text, tool_events = direct
            for ev in tool_events:
                emit({"type": "tool_result", "data": ev})
            emit({"type": "token", "text": reply_text})
            msg = self.db.add_message(
                conversation_id=conversation_id,
                role="assistant",
                content=reply_text,
                tool_events=tool_events,
            )
            emit({"type": "done", "message": msg})
            return msg

        if generator_override is not None:
            generator = generator_override
        else:
            model, tokenizer = self.runtime.ensure_loaded(checkpoint_id)
            generator = TextGenerator(model, tokenizer, device=self.runtime.device)

        # RAG-Kontext holen (Größe passend zum Kontextfenster des Modells skalieren)
        rag_sources: list[dict[str, Any]] = []
        rag_context_text: str | None = None
        if rag_on:
            raw_hits = self.rag.search(
                user_message,
                collection_name=rag_collection,
                top_k=min(cfg.rag_top_k, 3),
                min_vector_sim=0.18,
                filter_stopwords=True,
            )
            hits = [
                h
                for h in raw_hits
                if h.vector_sim >= 0.22 or (h.bm25_rank is not None and h.vector_sim >= 0.16)
            ]
            if hits:
                rag_sources = [h.to_dict() for h in hits]
                model_obj = getattr(generator, "model", None)
                ctx_len = model_obj.config.max_seq_len if model_obj is not None else 1024
                rag_max_chars = min(900, max(400, ctx_len // 2))
                rag_context_text = self.rag.format_context(hits, max_chars=rag_max_chars)
                emit({"type": "rag_context", "sources": rag_sources})

        conv = self.db.get_conversation(conversation_id)
        history_msgs = [
            {"role": m["role"], "content": m["content"]}
            for m in (conv["messages"] if conv else [])[-12:]
        ]

        sys_prompt = build_system_prompt(active_mode, cfg.system_prompt)

        max_steps = cfg.permissions.max_agent_steps if active_mode == "agent" else 1
        collected_thoughts: list[str] = []
        collected_tool_events: list[dict[str, Any]] = []
        final_content = ""

        for step_idx in range(max_steps):
            prompt = format_chat_prompt(
                history_msgs,
                system_prompt=sys_prompt,
                rag_context=rag_context_text,
                add_generation_prompt=True,
            )
            stream_kwargs: dict[str, Any] = {}
            prefix = ""
            if effort_prof.think is not None:
                # Medium/High: Antwort beginnt im Denkblock, Generator erzwingt das Denkbudget
                prefix = THINK_PREFIX
                prompt += prefix
                stream_kwargs = {"think": effort_prof.think, "min_new_tokens": effort_prof.min_answer_tokens}
            raw_chunks: list[str] = []
            in_think = bool(prefix)
            think_buf = ""
            answer_started = not in_think  # Zeilenumbrüche direkt nach <|/think|> nicht als Antwort streamen
            for chunk in generator.stream(
                prompt,
                sampling=samp,
                cancel_event=cancel_event,
                skip_special_tokens=False,
                **stream_kwargs,
            ):
                if not chunk.text:
                    continue
                raw_chunks.append(chunk.text)
                text = chunk.text
                if in_think:
                    # Denkphase live als „thinking“ streamen, danach normal als Antwort-Tokens
                    start = len(think_buf)
                    think_buf += text
                    if _THINK_END not in think_buf:
                        emit({"type": "thinking", "text": text, "step": step_idx})
                        continue
                    before, text = think_buf.split(_THINK_END, 1)
                    if len(before) > start:
                        emit({"type": "thinking", "text": before[start:], "step": step_idx})
                    in_think = False
                if not answer_started:
                    text = text.lstrip("\r\n")
                    answer_started = bool(text)
                if text:
                    emit({"type": "token", "text": text, "step": step_idx})

            raw_output = prefix + "".join(raw_chunks)
            parsed = parse_assistant_output(raw_output)
            if parsed.thought:
                collected_thoughts.append(parsed.thought)
                emit({"type": "thought", "text": parsed.thought, "step": step_idx})

            # Im Chat-Modus oder ohne Tool-Call beenden
            if active_mode != "agent" or parsed.tool_call is None:
                final_content = parsed.content or raw_output.strip()
                if not final_content.strip():
                    final_content = (
                        "(Leere Modell-Ausgabe — das Modell hat bisher nur wenige Schritte trainiert "
                        "und direkt ein Stop-Token erzeugt. Trainiere weitere Schritte oder versuche es erneut.)"
                    )
                break

            # Agent-Modus: Tool-Call prüfen & ausführen
            t_name = str(parsed.tool_call.get("name", ""))
            t_args = parsed.tool_call.get("arguments") or {}
            if not isinstance(t_args, dict):
                t_args = {}
            call_id = str(uuid.uuid4())[:8]

            req = registry.build_preview(call_id, t_name, t_args)
            decision = guard.check_category(req.category)
            emit(
                {
                    "type": "tool_request",
                    "data": {
                        "call_id": req.call_id,
                        "name": req.name,
                        "category": req.category,
                        "arguments": req.arguments,
                        "preview": req.preview,
                        "diff": req.diff,
                        "policy": decision.action,
                    },
                }
            )

            approved = False
            if decision.action == "allow":
                approved = True
            elif decision.action == "deny":
                approved = False
            elif decision.action == "ask":
                approved = approval_callback(req) if approval_callback is not None else False

            if not approved:
                tool_payload = {"ok": False, "error": f"Tool '{t_name}' wurde blockiert oder vom Nutzer abgelehnt."}
                ev = {
                    "call_id": call_id,
                    "name": t_name,
                    "arguments": t_args,
                    "ok": False,
                    "approved": False,
                    "error": tool_payload["error"],
                }
            else:
                res = registry.execute(req)
                tool_payload = {"ok": res.ok, "output": res.output, "error": res.error}
                ev = {
                    "call_id": call_id,
                    "name": t_name,
                    "arguments": t_args,
                    "ok": res.ok,
                    "approved": True,
                    "output": res.output,
                    "error": res.error,
                }

            collected_tool_events.append(ev)
            emit({"type": "tool_result", "data": ev})

            history_msgs.append(
                {
                    "role": "assistant",
                    "thought": parsed.thought,
                    "tool_call": json.dumps(parsed.tool_call, ensure_ascii=False),
                    "content": parsed.content,
                }
            )
            history_msgs.append(
                {
                    "role": "tool",
                    "content": json.dumps(tool_payload, ensure_ascii=False)[:4000],
                }
            )
            final_content = parsed.content
        else:
            if not final_content:
                final_content = "Maximale Anzahl an Agent-Schritten erreicht."

        msg = self.db.add_message(
            conversation_id=conversation_id,
            role="assistant",
            content=final_content,
            thought="\n---\n".join(collected_thoughts) if collected_thoughts else None,
            tool_events=collected_tool_events,
            rag_sources=rag_sources,
        )
        emit({"type": "done", "message": msg})
        return msg
