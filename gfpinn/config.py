"""Runtime helpers shared by examples and tests."""

from __future__ import annotations

import random

import numpy as np
import torch


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int = 2026) -> None:
    """Seed Python, NumPy, and PyTorch without forcing deterministic kernels."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

