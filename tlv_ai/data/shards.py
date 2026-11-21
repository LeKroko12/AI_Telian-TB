"""Memory-Mapped Binary Token-Shards sowie SFT- und DPO-PyTorch-Datasets."""

from __future__ import annotations

import bisect
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import torch
from torch.utils.data import Dataset

from tlv_ai.data.cleaning import clean_text, is_high_quality
from tlv_ai.data.extractors import iter_text_blocks
from tlv_ai.tokenizer.bpe import TLVTokenizer
from tlv_ai.tokenizer.special_tokens import format_chat_prompt, tokenize_sft_conversation

_WORKER_TOKENIZER: TLVTokenizer | None = None


def _init_tok_worker(tok_state: dict[str, Any]) -> None:
    global _WORKER_TOKENIZER
    _WORKER_TOKENIZER = TLVTokenizer(
        merges=tok_state["merges"],
        special_tokens=tok_state["special_tokens"],
        pattern=tok_state["pattern"],
    )


def _encode_blocks_worker(blocks: list[str]) -> list[list[int]]:
    assert _WORKER_TOKENIZER is not None
    tok = _WORKER_TOKENIZER
    return [tok.encode(b, add_bos=True, add_eos=True) for b in blocks]


def _iter_normalized_blocks(items: Iterable[str | Path], target_chars: int = 3000) -> Iterator[str]:
    for item in items:
        if isinstance(item, Path):
            if item.exists():
                yield from iter_text_blocks(item, target_chars=target_chars)
            continue
        t = str(item)
        if not t.strip():
            continue
        if len(t) <= 4000:
            yield t
            continue
        buf_parts: list[str] = []
        buf_len = 0
        for para in t.split("\n\n"):
            p = para.strip()
            if not p:
                continue
            if len(p) > target_chars * 2:
                if buf_parts:
                    yield "\n\n".join(buf_parts)
                    buf_parts = []
                    buf_len = 0
                for i in range(0, len(p), target_chars):
                    piece = p[i : i + target_chars].strip()
                    if piece:
                        yield piece
                continue
            if buf_len + len(p) > target_chars and buf_parts:
                yield "\n\n".join(buf_parts)
                buf_parts = []
                buf_len = 0
            buf_parts.append(p)
            buf_len += len(p) + 2
        if buf_parts:
            yield "\n\n".join(buf_parts)


def build_pretrain_shards(
    texts: Iterable[str | Path],
    tokenizer: TLVTokenizer,
    output_dir: str | Path,
    *,
    val_ratio: float = 0.05,
    shard_size_tokens: int = 2_000_000,
    seed: int = 42,
    workers: int | None = None,
) -> dict[str, Any]:
    """
    Tokenisiert beliebige Korpora (Text-Iteratoren oder Dateipfade via Streaming)
    parallel in train_*.bin und val_*.bin Memory-Mapped Shards (uint16/uint32).
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    for old in out.glob("*.bin"):
        old.unlink(missing_ok=True)

    np_dtype = np.uint16 if tokenizer.vocab_size <= 65535 else np.uint32
    dtype_name = "uint16" if np_dtype == np.uint16 else "uint32"

    effective_workers = min(8, os.cpu_count() or 1) if workers is None else max(1, int(workers))
    explicit_parallel = workers is not None and workers > 1

    seen_hashes: set[bytes] = set()
    doc_count = 0
    dropped_dup = 0
    dropped_quality = 0

    train_shards: list[str] = []
    val_shards: list[str] = []
    train_buf: list[int] = []
    val_buf: list[int] = []
    train_tokens = 0
    val_tokens = 0

    def flush_shard(prefix: str, buf: list[int], shard_list: list[str], *, only_full: bool) -> int:
        written = 0
        while len(buf) >= shard_size_tokens or (not only_full and buf):
            take = shard_size_tokens if len(buf) >= shard_size_tokens else len(buf)
            chunk = buf[:take]
            del buf[:take]
            fname = f"{prefix}_{len(shard_list):04d}.bin"
            np.asarray(chunk, dtype=np_dtype).tofile(out / fname)
            shard_list.append(fname)
            written += take
        return written

    def is_val_block(digest: bytes) -> bool:
        split_hash = hashlib.sha256(f"{seed}:".encode("utf-8") + digest).digest()
        frac = int.from_bytes(split_hash[:8], "big") / float(1 << 64)
        return frac < val_ratio

    # Streaming in handlichen Batch-Paketen, um RAM auch bei 500+ MB niedrig zu halten
    pool: Any = None
    chunk_size = 64
    batch_limit = max(chunk_size, effective_workers * chunk_size * 4)

    def ensure_pool() -> Any:
        nonlocal pool
        if pool is None and effective_workers > 1:
            tok_state = {
                "merges": tokenizer.merges,
                "special_tokens": tokenizer.special_tokens,
                "pattern": tokenizer.pattern,
            }
            ctx = multiprocessing.get_context("spawn")
            pool = ctx.Pool(processes=effective_workers, initializer=_init_tok_worker, initargs=(tok_state,))
        return pool

    def process_batch(batch_items: list[tuple[bool, str]], *, allow_pool: bool) -> None:
        nonlocal train_tokens, val_tokens
        if not batch_items:
            return
        texts_only = [b for _, b in batch_items]
        if allow_pool and effective_workers > 1 and (explicit_parallel or len(texts_only) >= 128):
            p = ensure_pool()
            sub_chunks = [texts_only[i : i + chunk_size] for i in range(0, len(texts_only), chunk_size)]
            encoded_lists: list[list[int]] = []
            for res_chunk in p.map(_encode_blocks_worker, sub_chunks):
                encoded_lists.extend(res_chunk)
        else:
            encoded_lists = [tokenizer.encode(t, add_bos=True, add_eos=True) for t in texts_only]

        for (to_val, _), ids in zip(batch_items, encoded_lists):
            if to_val:
                val_buf.extend(ids)
                if len(val_buf) >= shard_size_tokens:
                    val_tokens += flush_shard("val", val_buf, val_shards, only_full=True)
            else:
                train_buf.extend(ids)
                if len(train_buf) >= shard_size_tokens:
                    train_tokens += flush_shard("train", train_buf, train_shards, only_full=True)

    pending: list[tuple[bool, str]] = []
    try:
        for raw_block in _iter_normalized_blocks(texts, target_chars=3000):
            cleaned = clean_text(raw_block)
            if not is_high_quality(cleaned, min_chars=15):
                dropped_quality += 1
                continue
            digest = hashlib.sha256(cleaned.encode("utf-8")).digest()
            if digest in seen_hashes:
                dropped_dup += 1
                continue
            seen_hashes.add(digest)
            doc_count += 1
            pending.append((is_val_block(digest), cleaned))
            if len(pending) >= batch_limit:
                process_batch(pending, allow_pool=True)
                pending.clear()

        if pending:
            process_batch(pending, allow_pool=explicit_parallel or doc_count >= 128)
            pending.clear()
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    if doc_count == 0:
        raise ValueError("Keine Texte zum Erstellen von Shards vorhanden.")

    # Edge-Case für winzige Testkorpora: sicherstellen, dass beide Splits >= 2 Tokens haben
    if not val_shards and len(val_buf) < 2 and len(train_buf) >= 4:
        split_idx = max(2, min(len(train_buf) - 2, int(len(train_buf) * (1.0 - val_ratio))))
        val_buf.extend(train_buf[split_idx:])
        del train_buf[split_idx:]
    elif not train_shards and len(train_buf) < 2 and len(val_buf) >= 4:
        split_idx = max(2, int(len(val_buf) * val_ratio))
        train_buf.extend(val_buf[split_idx:])
        del val_buf[split_idx:]

    train_tokens += flush_shard("train", train_buf, train_shards, only_full=False)
    val_tokens += flush_shard("val", val_buf, val_shards, only_full=False)

    manifest = {
        "dtype": dtype_name,
        "vocab_size": tokenizer.vocab_size,
        "train_shards": train_shards,
        "val_shards": val_shards,
        "total_train_tokens": train_tokens,
        "total_val_tokens": val_tokens,
        "document_count": doc_count,
        "dropped_duplicate": dropped_dup,
        "dropped_quality": dropped_quality,
        "workers": effective_workers,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


class MemmapPretrainDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """RAM-sparsames Pre-Training-Dataset über np.memmap-Shards mit O(log N)-Lookup."""

    def __init__(self, shard_dir: str | Path, split: str = "train", seq_len: int = 512) -> None:
        self.shard_dir = Path(shard_dir)
        manifest = json.loads((self.shard_dir / "manifest.json").read_text(encoding="utf-8"))
        self.dtype = np.uint16 if manifest["dtype"] == "uint16" else np.uint32
        self.seq_len = seq_len

        shard_names = manifest["train_shards"] if split == "train" else manifest["val_shards"]
        self.arrays: list[np.memmap] = []
        self.cumulative_blocks: list[int] = [0]

        for name in shard_names:
            arr = np.memmap(self.shard_dir / name, dtype=self.dtype, mode="r")
            if len(arr) >= 2:
                self.arrays.append(arr)
                n_blocks = max(1, (len(arr) - 1) // seq_len)
                self.cumulative_blocks.append(self.cumulative_blocks[-1] + n_blocks)

        if not self.arrays:
            raise ValueError(f"Keine gültigen '{split}'-Shards in {self.shard_dir} gefunden.")

    def __len__(self) -> int:
        return self.cumulative_blocks[-1]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        total = self.cumulative_blocks[-1]
        if idx < 0:
            idx += total
        if idx < 0 or idx >= total:
            raise IndexError(f"Shard-Block-Index {idx} außerhalb [0, {total})")

        shard_i = bisect.bisect_right(self.cumulative_blocks, idx) - 1
        arr = self.arrays[shard_i]
        local_block = idx - self.cumulative_blocks[shard_i]
        start = local_block * self.seq_len
        end = start + self.seq_len

        if len(arr) >= end:
            chunk = np.array(arr[start:end], dtype=np.int64)
            x = torch.from_numpy(chunk)
            return x, x.clone()

        raw = np.array(arr[start:], dtype=np.int64)
        x = torch.zeros(self.seq_len, dtype=torch.long)
        y = torch.full((self.seq_len,), -100, dtype=torch.long)
        n = min(len(raw), self.seq_len)
        x[:n] = torch.from_numpy(raw[:n])
        y[:n] = torch.from_numpy(raw[:n])
        return x, y


class SFTDataset(Dataset[tuple[list[int], list[int]]]):
    """Supervised Fine-Tuning Dataset mit Assistant-Only Loss-Masking."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer: TLVTokenizer,
        *,
        max_seq_len: int = 1024,
        drop_incomplete: bool = False,
    ) -> None:
        self.samples: list[tuple[list[int], list[int]]] = []
        for rec in records:
            ids, labels = tokenize_sft_conversation(
                tokenizer,
                rec["messages"],
                max_length=max_seq_len,
                rag_context=rec.get("rag_context"),
                drop_incomplete=drop_incomplete,
            )
            if len(ids) >= 2 and any(lb != -100 for lb in labels[1:]):
                self.samples.append((ids, labels))
        if not self.samples:
            raise ValueError("Keine gültigen SFT-Beispiele mit Assistant-Tokens gefunden.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        return self.samples[idx]


def collate_sft_batch(
    batch: list[tuple[list[int], list[int]]],
    pad_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(x) for x, _ in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    for i, (ids, lbs) in enumerate(batch):
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
        labels[i, :n] = torch.tensor(lbs, dtype=torch.long)
    return input_ids, labels


class DPODataset(Dataset[dict[str, list[int]]]):
    """Direct Preference Optimization Dataset (prompt + chosen vs rejected)."""

    def __init__(
        self,
        records: list[dict[str, str]],
        tokenizer: TLVTokenizer,
        *,
        max_seq_len: int = 1024,
    ) -> None:
        self.samples: list[dict[str, list[int]]] = []
        for rec in records:
            prompt_str = format_chat_prompt(
                [{"role": "user", "content": rec["prompt"]}],
                add_generation_prompt=True,
            )
            prompt_ids = tokenizer.encode(prompt_str, add_bos=False, add_eos=False)
            chosen_resp = tokenizer.encode(rec["chosen"].strip() + "\n<|end|>\n", add_bos=False, add_eos=False)
            rejected_resp = tokenizer.encode(rec["rejected"].strip() + "\n<|end|>\n", add_bos=False, add_eos=False)

            c_ids = (prompt_ids + chosen_resp)[:max_seq_len]
            c_labels = ([-100] * len(prompt_ids) + chosen_resp)[:max_seq_len]

            r_ids = (prompt_ids + rejected_resp)[:max_seq_len]
            r_labels = ([-100] * len(prompt_ids) + rejected_resp)[:max_seq_len]

            if any(x != -100 for x in c_labels[1:]) and any(x != -100 for x in r_labels[1:]):
                self.samples.append(
                    {
                        "chosen_ids": c_ids,
                        "chosen_labels": c_labels,
                        "rejected_ids": r_ids,
                        "rejected_labels": r_labels,
                    }
                )
        if not self.samples:
            raise ValueError("Keine gültigen DPO-Präferenzpaare gefunden.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]
