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
) -> tuple[list[int], list[int]]:
    """
    Tokenisiert eine Konversation für SFT mit Assistant-Only Loss-Masking.
    Nur Assistant-Spans (inkl. <|think|>, <|tool_call|> und <|end|>) erhalten Labels;
    System-, User- und Tool-Result-Tokens werden mit -100 maskiert.
    """
    input_ids: list[int] = [tokenizer.special_ids.bos_id]
    labels: list[int] = [-100]

    if rag_context and rag_context.strip():
        ctx_ids = tokenizer.encode(f"<|context|>\n{rag_context.strip()}\n<|/context|>\n", add_bos=False, add_eos=False)
        input_ids.extend(ctx_ids)
        labels.extend([-100] * len(ctx_ids))

    for msg in messages:
        role = msg.get("role", "user")
        content = str(msg.get("content", "")).strip()
        thought = msg.get("thought")
        tool_call = msg.get("tool_call")

        if role == "system":
            toks = tokenizer.encode(f"<|system|>\n{content}\n<|end|>\n", add_bos=False, add_eos=False)
            input_ids.extend(toks)
            labels.extend([-100] * len(toks))
        elif role == "user":
            toks = tokenizer.encode(f"<|user|>\n{content}\n<|end|>\n", add_bos=False, add_eos=False)
            input_ids.extend(toks)
            labels.extend([-100] * len(toks))
        elif role == "tool":
            toks = tokenizer.encode(f"<|tool_result|>\n{content}\n<|/tool_result|>\n", add_bos=False, add_eos=False)
            input_ids.extend(toks)
            labels.extend([-100] * len(toks))
        elif role == "assistant":
            header = tokenizer.encode("<|assistant|>\n", add_bos=False, add_eos=False)
            input_ids.extend(header)
            labels.extend([-100] * len(header))

            inner: list[str] = []
            if thought:
                inner.append(f"<|think|>\n{str(thought).strip()}\n<|/think|>")
            if tool_call:
                inner.append(f"<|tool_call|>\n{str(tool_call).strip()}\n<|/tool_call|>")
            if content:
                inner.append(content)
            body = "\n".join(inner) + "\n<|end|>\n"
            body_toks = tokenizer.encode(body, add_bos=False, add_eos=False)
            input_ids.extend(body_toks)
            labels.extend(body_toks)

    if len(input_ids) > max_length:
        input_ids = input_ids[:max_length]
        labels = labels[:max_length]

    return input_ids, labels
