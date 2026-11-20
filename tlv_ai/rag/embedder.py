"""100 % eigener Offline-Vektorisierer (Char- & Word-N-Gram Feature-Hashing, 0 Fremdgewichte)."""

from __future__ import annotations

import hashlib
import re

import numpy as np

_WORD_RE = re.compile(r"[0-9A-Za-zÄÖÜäöüß_]+")


class HybridHasherEmbedder:
    """
    Erzeugt deterministische, L2-normalisierte Float32-Vektoren für Deutsch, Englisch & Code
    mittels Signed Feature-Hashing über Wort-Unigramme, Wort-Bigramme und Zeichen-3..5-Gramme.
    Vorteil: Kein fremdes Embedding-Modell, kein Vokabular-Drift bei inkrementellem Indexieren,
    stark bei deutschen Komposita und Code-Bezeichnern.
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    @staticmethod
    def _hash_bucket(feature: str, dim: int) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        bucket = val % dim
        sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
        return bucket, sign

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        lowered = text.lower()
        words = _WORD_RE.findall(lowered)
        if not words:
            return vec

        # 1. Wort-Unigramme (hohes Gewicht)
        for w in words:
            b, s = self._hash_bucket(f"w:{w}", self.dim)
            vec[b] += s * 2.0

            # 2. Subword / Zeichen-3..4-Gramme für deutsche Komposita & snake_case/camelCase
            if len(w) >= 3:
                padded = f"^{w}$"
                for n in (3, 4):
                    if len(padded) >= n:
                        for i in range(len(padded) - n + 1):
                            b2, s2 = self._hash_bucket(f"c{n}:{padded[i : i + n]}", self.dim)
                            vec[b2] += s2 * 0.6

        # 3. Wort-Bigramme (Kontext-Signal)
        for i in range(len(words) - 1):
            b, s = self._hash_bucket(f"bg:{words[i]}_{words[i + 1]}", self.dim)
            vec[b] += s * 1.2

        # Sublineare TF-Dämpfung + L2-Normierung
        vec = np.sign(vec) * np.log1p(np.abs(vec))
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec /= norm
        return vec

    def to_bytes(self, vec: np.ndarray) -> bytes:
        return np.asarray(vec, dtype=np.float32).tobytes()

    def from_bytes(self, blob: bytes) -> np.ndarray:
        return np.frombuffer(blob, dtype=np.float32)
