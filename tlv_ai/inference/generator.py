"""Streaming-Textgenerator mit KV-Cache, Top-K/Top-P/Min-P & Repetition-Penalty."""

from __future__ import annotations

import dataclasses
import threading
import time
from dataclasses import dataclass
from typing import Iterator

import torch
import torch.nn.functional as F

from tlv_ai.core.config import SamplingConfig
from tlv_ai.inference.effort import ThinkBudget

THINK_GRACE_TOKENS = 48  # so viele Tokens darf ein Gedanke über das Budget hinaus, um den Satz zu beenden
_SENTENCE_ENDS = (".", "!", "?", ":", "\n")
from tlv_ai.inference.kv_cache import KVCache
from tlv_ai.model.transformer import TLVTransformer
from tlv_ai.tokenizer.bpe import TLVTokenizer


@dataclass
class GenerationChunk:
    token_id: int
    text: str
    finished: bool = False
    finish_reason: str | None = None
    tokens_generated: int = 0
    tokens_per_sec: float = 0.0


def sample_next_token(
    logits: torch.Tensor,
    *,
    generated_ids: list[int],
    sampling: SamplingConfig,
    generator: torch.Generator | None = None,
) -> int:
    """Wendet Repetition-Penalty, Temperature, Top-K, Top-P und Min-P auf Logits an."""
    scores = logits.float().clone()

    if sampling.repetition_penalty > 1.0 and generated_ids:
        recent = set(generated_ids[-128:])
        for tid in recent:
            if 0 <= tid < scores.numel():
                if scores[tid] < 0:
                    scores[tid] *= sampling.repetition_penalty
                else:
                    scores[tid] /= sampling.repetition_penalty

    if sampling.temperature <= 0.0:
        return int(torch.argmax(scores).item())

    scores = scores / sampling.temperature

    # Top-K Filter
    if sampling.top_k > 0 and sampling.top_k < scores.numel():
        top_vals, _ = torch.topk(scores, sampling.top_k)
        cutoff = top_vals[-1]
        scores = torch.where(scores < cutoff, torch.full_like(scores, float("-inf")), scores)

    probs = F.softmax(scores, dim=-1)

    # Min-P Filter
    if sampling.min_p > 0.0:
        max_prob = probs.max()
        min_thresh = max_prob * sampling.min_p
        probs = torch.where(probs < min_thresh, torch.zeros_like(probs), probs)

    # Top-P (Nucleus) Filter
    if sampling.top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_mask = cum_probs > sampling.top_p
        remove_mask[1:] = remove_mask[:-1].clone()
        remove_mask[0] = False
        sorted_probs = torch.where(remove_mask, torch.zeros_like(sorted_probs), sorted_probs)
        probs = torch.zeros_like(probs).scatter_(0, sorted_idx, sorted_probs)

    total = probs.sum()
    if not torch.isfinite(total) or total <= 0:
        return int(torch.argmax(logits).item())
    probs = probs / total

    next_id = torch.multinomial(probs, num_samples=1, generator=generator)
    return int(next_id.item())


class TextGenerator:
    """Hochperformante Streaming-Inferenz über TLVTransformer + TLVTokenizer."""

    def __init__(
        self,
        model: TLVTransformer,
        tokenizer: TLVTokenizer,
        *,
        device: str | torch.device | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device) if device is not None else next(model.parameters()).device

    @torch.inference_mode()
    def stream(
        self,
        prompt: str,
        *,
        sampling: SamplingConfig | None = None,
        stop_token_ids: set[int] | None = None,
        stop_strings: list[str] | None = None,
        cancel_event: threading.Event | None = None,
        skip_special_tokens: bool = False,
        min_new_tokens: int = 6,
        think: ThinkBudget | None = None,
    ) -> Iterator[GenerationChunk]:
        """Streamt Tokens. Mit `think` steht der Prompt bereits in einem offenen <|think|>-Block:
        Stop-Tokens sind dort gesperrt, <|/think|> erst ab `think.min_tokens` erlaubt und ab
        `think.max_tokens` erzwungen. `min_new_tokens` gilt danach für die eigentliche Antwort."""
        cfg = sampling or SamplingConfig()
        was_training = self.model.training
        self.model.eval()

        stop_ids = set(stop_token_ids) if stop_token_ids is not None else {
            self.tokenizer.eos_id,
            self.tokenizer.special_ids.end_id,
        }
        stops = stop_strings or []

        rng: torch.Generator | None = None
        if cfg.seed is not None:
            rng = torch.Generator(device=self.device)
            rng.manual_seed(cfg.seed)

        prompt_ids = self.tokenizer.encode(prompt, add_bos=False, add_eos=False, allow_special=True)
        if not prompt_ids:
            prompt_ids = [self.tokenizer.bos_id]

        # Prompt ggf. von links kürzen, aber IMMER Budget für die Antwort reservieren
        max_ctx = self.model.config.max_seq_len
        reserve_gen = min(cfg.max_new_tokens, max(32, max_ctx // 2))
        max_prompt_tokens = max(16, max_ctx - reserve_gen)
        if len(prompt_ids) > max_prompt_tokens:
            prompt_ids = prompt_ids[-max_prompt_tokens:]

        kv_cache = KVCache(self.model.config.n_layers)
        generated: list[int] = []
        emitted_text = ""
        t0 = time.perf_counter()

        try:
            # 1. Prefill
            inp = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
            logits, _ = self.model(inp, kv_cache=kv_cache, start_pos=0, last_only=True)
            assert logits is not None
            next_logits = logits[0, -1, :]

            max_steps = min(cfg.max_new_tokens, max(1, max_ctx - len(prompt_ids)))
            special = self.tokenizer.special_ids
            think_end_id = special.think_end_id
            in_think = think is not None
            think_max = think_min = 0
            if think is not None:
                # Denken darf höchstens die Hälfte des verfügbaren Budgets belegen – der Rest bleibt für die Antwort
                think_max = max(1, min(think.max_tokens, max_steps // 2))
                think_min = min(think.min_tokens, think_max)
            # Im Denkblock sind alle Steuer-Tokens außer <|/think|> gesperrt (kein Stop, kein Tool-Call mitten im Denken)
            think_blocked = (set(dataclasses.astuple(special)) | set(stop_ids)) - {think_end_id}
            think_count = 0
            answer_count = 0
            answer_min = min(max(0, min_new_tokens), max_steps)
            for step in range(max_steps):
                if cancel_event is not None and cancel_event.is_set():
                    elapsed = max(time.perf_counter() - t0, 1e-6)
                    yield GenerationChunk(
                        token_id=-1,
                        text="",
                        finished=True,
                        finish_reason="cancelled",
                        tokens_generated=len(generated),
                        tokens_per_sec=len(generated) / elapsed,
                    )
                    return

                forced: int | None = None
                blocked: set[int] = set()
                if in_think:
                    # Budget erschöpft → Denkblock am nächsten Satzende schließen (spätestens nach THINK_GRACE_TOKENS)
                    if think_count >= think_max + THINK_GRACE_TOKENS or (
                        think_count >= think_max and emitted_text.rstrip(" ").endswith(_SENTENCE_ENDS)
                    ):
                        forced = think_end_id
                    else:
                        blocked = set(think_blocked)
                        if think_count < think_min:
                            blocked.add(think_end_id)
                elif answer_count < answer_min:
                    blocked = set(stop_ids)

                if forced is not None:
                    next_id = forced
                else:
                    step_logits = next_logits
                    if blocked:
                        step_logits = next_logits.clone()
                        for sid in blocked:
                            if 0 <= sid < step_logits.numel():
                                step_logits[sid] = float("-inf")
                    next_id = sample_next_token(
                        step_logits,
                        generated_ids=generated,
                        sampling=cfg,
                        generator=rng,
                    )

                if in_think:
                    if next_id == think_end_id:
                        in_think = False
                    else:
                        think_count += 1
                elif next_id in stop_ids:
                    elapsed = max(time.perf_counter() - t0, 1e-6)
                    yield GenerationChunk(
                        token_id=next_id,
                        text="",
                        finished=True,
                        finish_reason="stop_token",
                        tokens_generated=len(generated),
                        tokens_per_sec=len(generated) / elapsed,
                    )
                    return
                else:
                    answer_count += 1

                generated.append(next_id)
                full_text = self.tokenizer.decode(generated, skip_special_tokens=skip_special_tokens)
                delta = full_text[len(emitted_text) :]
                emitted_text = full_text

                # Stop-Strings prüfen
                hit_stop = False
                for s in stops:
                    if s and emitted_text.endswith(s):
                        hit_stop = True
                        break

                elapsed = max(time.perf_counter() - t0, 1e-6)
                yield GenerationChunk(
                    token_id=next_id,
                    text=delta,
                    finished=hit_stop,
                    finish_reason="stop_string" if hit_stop else None,
                    tokens_generated=len(generated),
                    tokens_per_sec=len(generated) / elapsed,
                )
                if hit_stop:
                    return

                # 2. Nächster Dekodierschritt mit KV-Cache
                cur_pos = kv_cache.seq_len
                if cur_pos >= max_ctx:
                    break
                step_inp = torch.tensor([[next_id]], dtype=torch.long, device=self.device)
                logits, _ = self.model(step_inp, kv_cache=kv_cache, start_pos=cur_pos, last_only=True)
                assert logits is not None
                next_logits = logits[0, -1, :]

            elapsed = max(time.perf_counter() - t0, 1e-6)
            yield GenerationChunk(
                token_id=-1,
                text="",
                finished=True,
                finish_reason="max_tokens",
                tokens_generated=len(generated),
                tokens_per_sec=len(generated) / elapsed,
            )
        finally:
            if was_training:
                self.model.train()

    def generate(
        self,
        prompt: str,
        *,
        sampling: SamplingConfig | None = None,
        stop_token_ids: set[int] | None = None,
        stop_strings: list[str] | None = None,
        skip_special_tokens: bool = False,
        min_new_tokens: int = 6,
        think: ThinkBudget | None = None,
    ) -> str:
        parts: list[str] = []
        for chunk in self.stream(
            prompt,
            sampling=sampling,
            stop_token_ids=stop_token_ids,
            stop_strings=stop_strings,
            skip_special_tokens=skip_special_tokens,
            min_new_tokens=min_new_tokens,
            think=think,
        ):
            if chunk.text:
                parts.append(chunk.text)
        return "".join(parts)
