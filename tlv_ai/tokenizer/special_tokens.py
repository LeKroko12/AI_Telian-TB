"""Spezial-Tokens sowie Chat-, Reasoning-, RAG- und Tool-Calling-Templates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tlv_ai.tokenizer.bpe import TLVTokenizer

SPECIAL_TOKENS: list[str] = [
    "<|pad|>",          # 0
    "<|bos|>",          # 1
    "<|eos|>",          # 2
    "<|unk|>",          # 3
    "<|system|>",       # 4
    "<|user|>",         # 5
    "<|assistant|>",    # 6
    "<|end|>",          # 7
    "<|think|>",        # 8
    "<|/think|>",       # 9
    "<|tool_call|>",    # 10
    "<|/tool_call|>",   # 11
    "<|tool_result|>",  # 12
    "<|/tool_result|>", # 13
    "<|context|>",      # 14
    "<|/context|>",     # 15
]


@dataclass(frozen=True)
class SpecialTokenIds:
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    unk_id: int = 3
    system_id: int = 4
    user_id: int = 5
    assistant_id: int = 6
    end_id: int = 7
    think_start_id: int = 8
    think_end_id: int = 9
    tool_call_start_id: int = 10
    tool_call_end_id: int = 11
    tool_result_start_id: int = 12
    tool_result_end_id: int = 13
    context_start_id: int = 14
    context_end_id: int = 15


SPECIAL_IDS = SpecialTokenIds()


def format_chat_prompt(
    messages: list[dict[str, Any]],
    *,
    system_prompt: str | None = None,
    rag_context: str | None = None,
    add_generation_prompt: bool = True,
) -> str:
    """Formatiert Nachrichten im nativen AI_LM_TLV-Chat/Agent-Protokoll."""
    parts: list[str] = ["<|bos|>"]

    has_system = any(m.get("role") == "system" for m in messages)
    if system_prompt and not has_system:
        parts.append(f"<|system|>\n{system_prompt.strip()}\n<|end|>\n")

    if rag_context and rag_context.strip():
        parts.append(f"<|context|>\n{rag_context.strip()}\n<|/context|>\n")

    for msg in messages:
        role = msg.get("role", "user")
        content = str(msg.get("content", "")).strip()
        thought = msg.get("thought")
        tool_call = msg.get("tool_call")

        if role == "system":
            parts.append(f"<|system|>\n{content}\n<|end|>\n")
        elif role == "user":
            parts.append(f"<|user|>\n{content}\n<|end|>\n")
        elif role == "tool":
            parts.append(f"<|tool_result|>\n{content}\n<|/tool_result|>\n")
        elif role == "assistant":
            inner: list[str] = []
            if thought:
                inner.append(f"<|think|>\n{str(thought).strip()}\n<|/think|>")
            if tool_call:
                inner.append(f"<|tool_call|>\n{str(tool_call).strip()}\n<|/tool_call|>")
            if content:
                inner.append(content)
            body = "\n".join(inner)
            parts.append(f"<|assistant|>\n{body}\n<|end|>\n")

    if add_generation_prompt:
        parts.append("<|assistant|>\n")

    return "".join(parts)


def tokenize_sft_conversation(
    tokenizer: "TLVTokenizer",
    messages: list[dict[str, Any]],
    *,
    max_length: int = 2048,
    rag_context: str | None = None,
    drop_incomplete: bool = False,
) -> tuple[list[int], list[int]]:
    """
    Tokenisiert eine Konversation für SFT mit Assistant-Only Loss-Masking.
    Nur Assistant-Spans (inkl. <|think|>, <|tool_call|> und <|end|>) erhalten Labels;
    System-, User- und Tool-Result-Tokens werden mit -100 maskiert.

    Bei Überlänge (> max_length) wird sauber auf vollständige Assistant-Turns
    gekürzt (damit <|end|> erhalten bleibt). Passt nicht einmal der erste
    Assistant-Turn in max_length, liefert `drop_incomplete=True` leere Listen.
    """
    prefix_ids: list[int] = [tokenizer.special_ids.bos_id]
    prefix_labels: list[int] = [-100]

    if rag_context and rag_context.strip():
        ctx_ids = tokenizer.encode(f"<|context|>\n{rag_context.strip()}\n<|/context|>\n", add_bos=False, add_eos=False)
        prefix_ids.extend(ctx_ids)
        prefix_labels.extend([-100] * len(ctx_ids))

    segments: list[tuple[str, list[int], list[int]]] = []
    for idx, msg in enumerate(messages):
        role = str(msg.get("role", "user"))
        content = str(msg.get("content", "")).strip()
        thought = msg.get("thought")
        tool_call = msg.get("tool_call")

        if role == "system":
            toks = tokenizer.encode(f"<|system|>\n{content}\n<|end|>\n", add_bos=False, add_eos=False)
            if idx == 0 and not segments:
                prefix_ids.extend(toks)
                prefix_labels.extend([-100] * len(toks))
            else:
                segments.append((role, toks, [-100] * len(toks)))
        elif role == "user":
            toks = tokenizer.encode(f"<|user|>\n{content}\n<|end|>\n", add_bos=False, add_eos=False)
            segments.append((role, toks, [-100] * len(toks)))
        elif role == "tool":
            toks = tokenizer.encode(f"<|tool_result|>\n{content}\n<|/tool_result|>\n", add_bos=False, add_eos=False)
            segments.append((role, toks, [-100] * len(toks)))
        elif role == "assistant":
            header = tokenizer.encode("<|assistant|>\n", add_bos=False, add_eos=False)
            inner: list[str] = []
            if thought:
                inner.append(f"<|think|>\n{str(thought).strip()}\n<|/think|>")
            if tool_call:
                inner.append(f"<|tool_call|>\n{str(tool_call).strip()}\n<|/tool_call|>")
            if content:
                inner.append(content)
            body = "\n".join(inner) + "\n<|end|>\n"
            body_toks = tokenizer.encode(body, add_bos=False, add_eos=False)
            seg_ids = header + body_toks
            seg_labels = ([-100] * len(header)) + body_toks
            segments.append((role, seg_ids, seg_labels))

    total_len = len(prefix_ids) + sum(len(s[1]) for s in segments)
    if total_len <= max_length:
        out_ids = list(prefix_ids)
        out_labels = list(prefix_labels)
        for _, s_ids, s_lbs in segments:
            out_ids.extend(s_ids)
            out_labels.extend(s_lbs)
        return out_ids, out_labels

    # Saubere Turn-weise Kürzung auf vollständige Assistant-Antworten inkl. <|end|>
    out_ids = list(prefix_ids)
    out_labels = list(prefix_labels)
    last_complete_assistant_len = 0
    for role, s_ids, s_lbs in segments:
        if len(out_ids) + len(s_ids) > max_length:
            break
        out_ids.extend(s_ids)
        out_labels.extend(s_lbs)
        if role == "assistant" and any(lb != -100 for lb in s_lbs):
            last_complete_assistant_len = len(out_ids)

    if last_complete_assistant_len > 0:
        return out_ids[:last_complete_assistant_len], out_labels[:last_complete_assistant_len]

    if drop_incomplete:
        return [], []

    # Fallback für sehr kurze Test-Sequenzlängen: hart auf max_length kappen
    raw_ids = list(prefix_ids)
    raw_labels = list(prefix_labels)
    for _, s_ids, s_lbs in segments:
        raw_ids.extend(s_ids)
        raw_labels.extend(s_lbs)
        if len(raw_ids) >= max_length:
            break
    return raw_ids[:max_length], raw_labels[:max_length]
