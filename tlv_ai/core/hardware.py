"""Hardware-Erkennung und RTX/CUDA-Optimierungsempfehlungen."""

from __future__ import annotations

import platform
from typing import Any

import psutil
import torch
from pydantic import BaseModel


class PresetRecommendation(BaseModel):
    preset: str
    micro_batch_size: int
    grad_accum_steps: int
    gradient_checkpointing: bool
    use_bf16: bool
    estimated_vram_gb: float
    feasible: bool
    note: str


class HardwareReport(BaseModel):
    os_name: str
    python_version: str
    torch_version: str
    cpu_cores_physical: int
    cpu_cores_logical: int
    ram_total_gb: float
    ram_available_gb: float
    cuda_available: bool
    cuda_version: str | None
    gpu_name: str | None
    vram_total_gb: float
    vram_used_gb: float
    vram_free_gb: float
    bf16_supported: bool
    recommended_device: str
    recommendations: list[PresetRecommendation]


def _build_recommendations(vram_gb: float, cuda_available: bool, bf16: bool) -> list[PresetRecommendation]:
    if not cuda_available:
        return [
            PresetRecommendation(
                preset="nano",
                micro_batch_size=2,
                grad_accum_steps=8,
                gradient_checkpointing=False,
                use_bf16=False,
                estimated_vram_gb=0.0,
                feasible=True,
                note="CPU-Modus aktiv (langsam; GPU mit CUDA empfohlen).",
            )
        ]

    specs = [
        ("nano", 1.4, 8, 4, False, "Ideal für schnelle Tests & Experimente (Minuten)."),
        ("small", 3.4, 4, 8, True, "Sehr schnell auf 8 GB VRAM, ideal für eigene Datensätze."),
        ("base", 5.0, 2, 16, True, "Starkes Allround-Modell mit Gradient-Checkpointing."),
        ("medium", 6.4, 1, 32, True, "Maximale Kapazität für 8 GB VRAM (Chunked-CE + Checkpointing)."),
    ]
    out: list[PresetRecommendation] = []
    for name, est_vram, mbs, accum, ckpt, note in specs:
        feasible = vram_gb >= (est_vram + 0.6)
        if not feasible:
            note = f"Benötigt ca. {est_vram + 0.6:.1f} GB VRAM (aktuell {vram_gb:.1f} GB)."
        out.append(
            PresetRecommendation(
                preset=name,
                micro_batch_size=mbs,
                grad_accum_steps=accum,
                gradient_checkpointing=ckpt,
                use_bf16=bf16,
                estimated_vram_gb=est_vram,
                feasible=feasible,
                note=note,
            )
        )
    return out


def inspect_hardware() -> HardwareReport:
    vm = psutil.virtual_memory()
    cuda_ok = torch.cuda.is_available()
    gpu_name: str | None = None
    vram_total = 0.0
    vram_used = 0.0
    vram_free = 0.0
    bf16_ok = False
    cuda_ver = torch.version.cuda

    if cuda_ok:
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        gpu_name = props.name
        vram_total = round(props.total_memory / (1024**3), 2)
        try:
            free_b, total_b = torch.cuda.mem_get_info(idx)
            vram_free = round(free_b / (1024**3), 2)
            vram_used = round((total_b - free_b) / (1024**3), 2)
        except Exception:
            vram_used = round(torch.cuda.memory_allocated(idx) / (1024**3), 2)
            vram_free = round(max(0.0, vram_total - vram_used), 2)
        bf16_ok = bool(torch.cuda.is_bf16_supported())

    return HardwareReport(
        os_name=f"{platform.system()} {platform.release()}",
        python_version=platform.python_version(),
        torch_version=torch.__version__,
        cpu_cores_physical=psutil.cpu_count(logical=False) or 1,
        cpu_cores_logical=psutil.cpu_count(logical=True) or 1,
        ram_total_gb=round(vm.total / (1024**3), 2),
        ram_available_gb=round(vm.available / (1024**3), 2),
        cuda_available=cuda_ok,
        cuda_version=cuda_ver,
        gpu_name=gpu_name,
        vram_total_gb=vram_total,
        vram_used_gb=vram_used,
        vram_free_gb=vram_free,
        bf16_supported=bf16_ok,
        recommended_device="cuda" if cuda_ok else "cpu",
        recommendations=_build_recommendations(vram_total, cuda_ok, bf16_ok),
    )


def current_vram_snapshot() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"cuda": False, "allocated_gb": 0.0, "reserved_gb": 0.0, "free_gb": 0.0, "total_gb": 0.0}
    idx = torch.cuda.current_device()
    free_b, total_b = torch.cuda.mem_get_info(idx)
    return {
        "cuda": True,
        "allocated_gb": round(torch.cuda.memory_allocated(idx) / (1024**3), 3),
        "reserved_gb": round(torch.cuda.memory_reserved(idx) / (1024**3), 3),
        "free_gb": round(free_b / (1024**3), 3),
        "total_gb": round(total_b / (1024**3), 3),
    }
