"""Known ground-motion input and sparse observation utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def synthetic_ground_motion(time: np.ndarray, pga: float = 2.5) -> np.ndarray:
    """Return a deterministic, nonstationary broadband acceleration record."""

    t = np.asarray(time, dtype=float)
    envelope = (1.0 - np.exp(-2.2 * t)) * np.exp(-0.22 * t)
    carrier = (
        0.75 * np.sin(2.0 * np.pi * 1.1 * t + 0.25)
        + 0.45 * np.sin(2.0 * np.pi * 2.8 * t)
        + 0.22 * np.sin(2.0 * np.pi * 6.5 * t + 0.70)
    )
    signal = envelope * carrier
    return float(pga) * signal / (np.max(np.abs(signal)) + 1.0e-12)


def load_ground_motion(path: str | Path, dt: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Load either ``acceleration`` or ``time, acceleration`` text/CSV data."""

    values = np.loadtxt(Path(path), delimiter="," if str(path).lower().endswith(".csv") else None)
    if values.ndim == 1:
        if dt is None:
            raise ValueError("dt is required for a one-column ground-motion file")
        acceleration = values
        time = np.arange(values.size, dtype=float) * float(dt)
    elif values.ndim == 2 and values.shape[1] >= 2:
        time, acceleration = values[:, 0], values[:, 1]
    else:
        raise ValueError("expected one acceleration column or two columns: time, acceleration")
    if time.size < 3 or np.any(np.diff(time) <= 0.0):
        raise ValueError("time must contain at least three strictly increasing samples")
    return np.asarray(time, dtype=float), np.asarray(acceleration, dtype=float)


def sparse_acceleration_observations(
    absolute_acceleration: np.ndarray,
    observed_dofs: list[int] | np.ndarray,
    noise_ratio: float = 0.0,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray]:
    """Select sensor DOFs and optionally add channel-wise Gaussian noise."""

    response = np.asarray(absolute_acceleration, dtype=float)
    dofs = np.asarray(observed_dofs, dtype=int)
    if response.ndim != 2:
        raise ValueError("absolute_acceleration must have shape [time, dof]")
    if dofs.ndim != 1 or dofs.size == 0 or np.any(dofs < 0) or np.any(dofs >= response.shape[1]):
        raise ValueError("observed_dofs contains an invalid structural DOF")
    observed = response[:, dofs].copy()
    if noise_ratio > 0.0:
        rng = np.random.default_rng(seed)
        scale = float(noise_ratio) * (np.std(observed, axis=0, keepdims=True) + 1.0e-12)
        observed += rng.normal(0.0, scale, observed.shape)
    return dofs, observed


def sparse_response_observations(
    displacement: np.ndarray,
    absolute_acceleration: np.ndarray,
    observed_dofs: list[int] | np.ndarray,
    noise_ratio: float = 0.0,
    seed: int = 2026,
) -> dict[str, np.ndarray]:
    """Create the displacement/absolute-acceleration observations used by STPIGL.

    Noise is scaled independently for every response type and sensor channel.
    The same sensor layout is used for displacement and acceleration.
    """

    displacement = np.asarray(displacement, dtype=float)
    absolute_acceleration = np.asarray(absolute_acceleration, dtype=float)
    if displacement.shape != absolute_acceleration.shape or displacement.ndim != 2:
        raise ValueError("displacement and absolute_acceleration must share shape [time, dof]")
    dofs = np.asarray(observed_dofs, dtype=int)
    if dofs.ndim != 1 or dofs.size == 0 or np.any(dofs < 0) or np.any(dofs >= displacement.shape[1]):
        raise ValueError("observed_dofs contains an invalid structural DOF")
    disp = displacement[:, dofs].copy()
    acceleration = absolute_acceleration[:, dofs].copy()
    if noise_ratio > 0.0:
        rng = np.random.default_rng(seed)
        disp_scale = float(noise_ratio) * (np.std(disp, axis=0, keepdims=True) + 1.0e-12)
        acc_scale = float(noise_ratio) * (np.std(acceleration, axis=0, keepdims=True) + 1.0e-12)
        disp += rng.normal(0.0, disp_scale, disp.shape)
        acceleration += rng.normal(0.0, acc_scale, acceleration.shape)
    return {"observed_dofs": dofs, "displacement": disp, "absolute_acceleration": acceleration}
