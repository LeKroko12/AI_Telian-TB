"""100 % From-Scratch Byte-Level BPE Tokenizer für Deutsch, Englisch und Code."""

from __future__ import annotations

import base64
import heapq
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import regex as re

from tlv_ai.tokenizer.special_tokens import SPECIAL_IDS, SPECIAL_TOKENS, SpecialTokenIds

# Unicode-bewusste Pre-Tokenisierung (inspiriert von GPT-4/Llama-3, optimiert für Deutsch + Code)
PRETOKENIZE_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


@dataclass
class TokenPiece:
    token_id: int
    text: str
    bytes_hex: str
    is_special: bool


class TLVTokenizer:
    """
    Vollständig eigenständiger Byte-Level BPE Tokenizer:
    - IDs 0..len(SPECIAL_TOKENS)-1: Reservierte Spezial-Tokens
    - IDs base_offset..base_offset+255: Alle 256 Rohbytes (0 % Unknown-Tokens)
    - IDs base_offset+256..vocab_size-1: Gelernte BPE-Merges
    """

    def __init__(
        self,
        merges: list[tuple[int, int]] | None = None,
        special_tokens: list[str] | None = None,
        pattern: str = PRETOKENIZE_PATTERN,
    ) -> None:
        self.special_tokens: list[str] = list(special_tokens or SPECIAL_TOKENS)
        self.pattern: str = pattern
        self._compiled_pattern = re.compile(self.pattern)
        self.special_to_id: dict[str, int] = {tok: i for i, tok in enumerate(self.special_tokens)}
        self.id_to_special: dict[int, str] = {i: tok for i, tok in enumerate(self.special_tokens)}
        self.byte_offset: int = len(self.special_tokens)
        self.special_ids: SpecialTokenIds = SPECIAL_IDS

        # Regex um Spezial-Tokens exakt und atomar abzutrennen
        escaped = [re.escape(tok) for tok in sorted(self.special_tokens, key=len, reverse=True)]
        self._special_split_re = re.compile("(" + "|".join(escaped) + ")")

        self.merges: list[tuple[int, int]] = []
        self.merge_ranks: dict[tuple[int, int], int] = {}
        self.merge_to_new_id: dict[tuple[int, int], int] = {}
        self.id_to_bytes: dict[int, bytes] = {
            self.byte_offset + b: bytes([b]) for b in range(256)
        }
        self._encode_cache: dict[bytes, tuple[int, ...]] = {}

        if merges:
            self._load_merges(merges)

    def _load_merges(self, merges: list[tuple[int, int]]) -> None:
        self.merges = [(int(a), int(b)) for a, b in merges]
        self.merge_ranks.clear()
        self.merge_to_new_id.clear()
        self.id_to_bytes = {self.byte_offset + b: bytes([b]) for b in range(256)}
        next_id = self.byte_offset + 256
        for rank, pair in enumerate(self.merges):
            a, b = pair
            self.merge_ranks[pair] = rank
            self.merge_to_new_id[pair] = next_id
            self.id_to_bytes[next_id] = self.id_to_bytes[a] + self.id_to_bytes[b]
            next_id += 1
        self._encode_cache.clear()

    @property
    def vocab_size(self) -> int:
        return self.byte_offset + 256 + len(self.merges)

    @property
    def pad_id(self) -> int:
        return self.special_to_id.get("<|pad|>", 0)

    @property
    def bos_id(self) -> int:
        return self.special_to_id.get("<|bos|>", 1)

    @property
    def eos_id(self) -> int:
        return self.special_to_id.get("<|eos|>", 2)

    def train(
        self,
        texts: Iterable[str],
        *,
        vocab_size: int = 8192,
        min_frequency: int = 2,
        max_chars: int = 12_000_000,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> dict[str, int]:
        """
        Trainiert den Byte-Level BPE Tokenizer per inkrementellem Heap + Inverted-Index
        mit ausgewogenem Stratified Sampling über alle Eingabedokumente.
        """
        base_vocab = self.byte_offset + 256
        target_merges = max(0, vocab_size - base_vocab)

        # 1. Ausgewogenes Sampling über alle Dokumente (damit DE, EN & Code alle repräsentiert sind)
        doc_list = [t for t in texts if t]
        total_available = sum(len(t) for t in doc_list)
        per_doc_limit = max_chars
        if total_available > max_chars and doc_list:
            per_doc_limit = max(20_000, max_chars // len(doc_list))

        chunk_counts: Counter[bytes] = Counter()
        total_chars = 0
        for text in doc_list:
            if total_chars >= max_chars:
                break
            budget = min(per_doc_limit, max_chars - total_chars)
            if len(text) > budget:
                # Gleichmäßig aus Anfang, Mitte und Ende des Dokuments samplen
                part = max(1, budget // 3)
                mid = max(0, (len(text) - part) // 2)
                text = text[:part] + "\n" + text[mid : mid + part] + "\n" + text[-part:]
            total_chars += len(text)
            # Spezial-Tokens beim Zählen überspringen
            for segment in self._special_split_re.split(text):
                if not segment or segment in self.special_to_id:
                    continue
                for match in self._compiled_pattern.findall(segment):
                    raw = match.encode("utf-8")
                    if raw:
                        chunk_counts[raw] += 1

        # 2. Wort-Tabelle als Listen von Token-IDs aufbauen
        words: list[list[int]] = []
        freqs: list[int] = []
        for raw_bytes, count in chunk_counts.items():
            if len(raw_bytes) < 2:
                continue
            words.append([self.byte_offset + b for b in raw_bytes])
            freqs.append(count)

        # 3. Initiale Paar-Häufigkeiten + Inverted-Index (pair -> Menge von Wort-Indizes)
        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        pair_to_words: dict[tuple[int, int], set[int]] = defaultdict(set)

        for wid, seq in enumerate(words):
            f = freqs[wid]
            for i in range(len(seq) - 1):
                p = (seq[i], seq[i + 1])
                pair_counts[p] += f
                pair_to_words[p].add(wid)

        # Max-Heap mittels negativem Zähler
        heap: list[tuple[int, tuple[int, int]]] = [
            (-cnt, pair) for pair, cnt in pair_counts.items() if cnt >= min_frequency
        ]
        heapq.heapify(heap)

        learned_merges: list[tuple[int, int]] = []
        next_id = base_vocab

        for merge_idx in range(target_merges):
            best_pair: tuple[int, int] | None = None
            best_count = 0
            while heap:
                neg_cnt, cand = heapq.heappop(heap)
                cur_cnt = pair_counts.get(cand, 0)
                if cur_cnt < min_frequency:
                    continue
                if -neg_cnt == cur_cnt:
                    best_pair = cand
                    best_count = cur_cnt
                    break
                # Veralteter Heap-Eintrag -> aktuellen Wert nachschieben
                heapq.heappush(heap, (-cur_cnt, cand))

            if best_pair is None or best_count < min_frequency:
                break

            a, b = best_pair
            new_tok = next_id
            next_id += 1
            learned_merges.append(best_pair)

            affected_wids = list(pair_to_words.pop(best_pair, ()))
            touched_pairs: set[tuple[int, int]] = set()

            for wid in affected_wids:
                seq = words[wid]
                if len(seq) < 2:
                    continue
                f = freqs[wid]

                # Prüfen, ob das Paar tatsächlich noch im Wort vorkommt
                new_seq: list[int] = []
                i = 0
                n = len(seq)
                changed = False
                while i < n:
                    if i < n - 1 and seq[i] == a and seq[i + 1] == b:
                        new_seq.append(new_tok)
                        i += 2
                        changed = True
                    else:
                        new_seq.append(seq[i])
                        i += 1
                if not changed:
                    continue

                # Alte Paar-Counts dieses Worts abziehen
                old_pairs_in_word = set()
                for j in range(len(seq) - 1):
                    p = (seq[j], seq[j + 1])
                    old_pairs_in_word.add(p)
                    pair_counts[p] = pair_counts.get(p, 0) - f
                    if pair_counts[p] <= 0:
                        pair_counts.pop(p, None)
                    touched_pairs.add(p)

                # Neue Paar-Counts dieses Worts addieren
                new_pairs_in_word = set()
                for j in range(len(new_seq) - 1):
                    p = (new_seq[j], new_seq[j + 1])
                    new_pairs_in_word.add(p)
                    pair_counts[p] = pair_counts.get(p, 0) + f
                    touched_pairs.add(p)

                # Inverted-Index aktualisieren
                for p in old_pairs_in_word - new_pairs_in_word:
                    s = pair_to_words.get(p)
                    if s is not None:
                        s.discard(wid)
                        if not s:
                            pair_to_words.pop(p, None)
                for p in new_pairs_in_word:
                    pair_to_words[p].add(wid)

                words[wid] = new_seq

            pair_counts.pop(best_pair, None)

            for p in touched_pairs:
                c = pair_counts.get(p, 0)
                if c >= min_frequency:
                    heapq.heappush(heap, (-c, p))

            if progress_callback and ((merge_idx + 1) % 250 == 0 or merge_idx + 1 == target_merges):
                progress_callback(merge_idx + 1, target_merges)

        self._load_merges(learned_merges)
        return {
            "vocab_size": self.vocab_size,
            "merges_learned": len(learned_merges),
            "unique_chunks": len(chunk_counts),
            "chars_processed": total_chars,
        }

    def _encode_chunk(self, raw_bytes: bytes) -> tuple[int, ...]:
        cached = self._encode_cache.get(raw_bytes)
        if cached is not None:
            return cached

        tokens = [self.byte_offset + b for b in raw_bytes]
        if len(tokens) <= 1 or not self.merge_ranks:
            res = tuple(tokens)
            if len(self._encode_cache) < 100_000:
                self._encode_cache[raw_bytes] = res
            return res

        merge_ranks = self.merge_ranks
        merge_to_new = self.merge_to_new_id

        while len(tokens) >= 2:
            best_rank = 10**12
            best_pair: tuple[int, int] | None = None
            for i in range(len(tokens) - 1):
                p = (tokens[i], tokens[i + 1])
                r = merge_ranks.get(p)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = p
            if best_pair is None:
                break
            a, b = best_pair
            new_id = merge_to_new[best_pair]
            merged: list[int] = []
            i = 0
            n = len(tokens)
            while i < n:
                if i < n - 1 and tokens[i] == a and tokens[i + 1] == b:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(tokens[i])
                    i += 1
            tokens = merged

        res = tuple(tokens)
        if len(self._encode_cache) < 100_000:
            self._encode_cache[raw_bytes] = res
        return res

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
        allow_special: bool = True,
    ) -> list[int]:
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)

        if not text:
            if add_eos:
                ids.append(self.eos_id)
            return ids

        segments = self._special_split_re.split(text) if allow_special else [text]
        for seg in segments:
            if not seg:
                continue
            if allow_special and seg in self.special_to_id:
                ids.append(self.special_to_id[seg])
                continue
            for piece in self._compiled_pattern.findall(seg):
                ids.extend(self._encode_chunk(piece.encode("utf-8")))

        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, token_ids: Iterable[int], *, skip_special_tokens: bool = False) -> str:
        out_parts: list[str] = []
        byte_buf = bytearray()

        def flush_bytes() -> None:
            if byte_buf:
                out_parts.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in token_ids:
            tid_int = int(tid)
            if tid_int in self.id_to_special:
                flush_bytes()
                if not skip_special_tokens:
                    out_parts.append(self.id_to_special[tid_int])
            else:
                b = self.id_to_bytes.get(tid_int)
                if b is not None:
                    byte_buf.extend(b)
        flush_bytes()
        return "".join(out_parts)

    def inspect(self, text: str) -> list[TokenPiece]:
        ids = self.encode(text, add_bos=False, add_eos=False, allow_special=True)
        pieces: list[TokenPiece] = []
        for tid in ids:
            if tid in self.id_to_special:
                tok = self.id_to_special[tid]
                pieces.append(TokenPiece(token_id=tid, text=tok, bytes_hex=tok.encode("utf-8").hex(), is_special=True))
            else:
                raw = self.id_to_bytes.get(tid, b"")
                pieces.append(
                    TokenPiece(
                        token_id=tid,
                        text=raw.decode("utf-8", errors="replace"),
                        bytes_hex=raw.hex(),
                        is_special=False,
                    )
                )
        return pieces

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "type": "tlv_byte_bpe",
            "pattern": self.pattern,
            "special_tokens": self.special_tokens,
            "vocab_size": self.vocab_size,
            "merges": [[a, b] for a, b in self.merges],
            "sample_vocab_preview": {
                str(tid): base64.b64encode(raw).decode("ascii")
                for tid, raw in list(self.id_to_bytes.items())[:16]
            },
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "TLVTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        merges = [(int(a), int(b)) for a, b in data.get("merges", [])]
        return cls(
            merges=merges,
            special_tokens=data.get("special_tokens", SPECIAL_TOKENS),
            pattern=data.get("pattern", PRETOKENIZE_PATTERN),
        )
