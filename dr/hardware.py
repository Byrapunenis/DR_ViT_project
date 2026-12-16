"""GPU / CPU settings tuned for an Ada-generation GPU (RTX 4070) and a many-core CPU.
None of these change the experimental protocol (batch size, epochs, optimiser stay the same)."""
from __future__ import annotations

import os

import torch


def setup_backend() -> None:
    """TF32 tensor-core matmuls/convolutions. cuDNN autotuning stays OFF: on the RTX 4070 it gave no
    speed-up but cost 60-90 s per new batch shape (it tries workspace-hungry algorithms that spill
    into shared system memory under Windows)."""
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")


def amp_dtype(dev: torch.device, name: str = "float16") -> torch.dtype:
    """fp16 by default: measured on an RTX 4070, EfficientNet-B3 runs 12.1 step/s in fp16 vs 9.6 in
    bf16 (ViT-B/16: equal). fp16 uses loss scaling (GradScaler) in train.py."""
    if name == "bfloat16" and dev.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def auto_workers(requested, train: bool = True) -> int:
    """'auto' -> 6 workers for training, 3 for evaluation. On Windows every worker re-imports torch,
    so startup grows with the count (4: 15 s, 6: 23 s, 12: 44 s) while 4-6 already feed the GPU
    faster than it trains (measured 20-23 batches/s vs 12-18 steps/s)."""
    if requested in (None, "auto"):
        cap = 6 if train else 3
        return max(0, min(cap, (os.cpu_count() or 4) - 2))
    return int(requested)


def worker_init(_worker_id: int) -> None:
    """One OpenCV / torch thread per loader worker avoids CPU oversubscription."""
    import cv2

    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def to_channels_last(model: torch.nn.Module, enabled: bool) -> torch.nn.Module:
    return model.to(memory_format=torch.channels_last) if enabled else model
