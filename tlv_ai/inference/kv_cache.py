"""KV-Cache für schnelle autoregressive Transformer-Generierung."""

from __future__ import annotations

import torch


class KVCache:
    """Speichert Key- und Value-Tensoren je Transformer-Layer."""

    def __init__(self, n_layers: int) -> None:
        self.n_layers = n_layers
        self._keys: list[torch.Tensor | None] = [None] * n_layers
        self._values: list[torch.Tensor | None] = [None] * n_layers

    @property
    def seq_len(self) -> int:
        k0 = self._keys[0]
        return 0 if k0 is None else int(k0.size(2))

    def update(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prev_k = self._keys[layer_idx]
        prev_v = self._values[layer_idx]
        if prev_k is None or prev_v is None:
            self._keys[layer_idx] = k
            self._values[layer_idx] = v
        else:
            self._keys[layer_idx] = torch.cat((prev_k, k), dim=2)
            self._values[layer_idx] = torch.cat((prev_v, v), dim=2)
        return self._keys[layer_idx], self._values[layer_idx]  # type: ignore[return-value]

    def reset(self) -> None:
        for i in range(self.n_layers):
            self._keys[i] = None
            self._values[i] = None
