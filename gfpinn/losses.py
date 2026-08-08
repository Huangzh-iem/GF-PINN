"""GF-PINN losses with an explicitly known external input."""

from __future__ import annotations

import torch


def known_input_residual(
    displacement: torch.Tensor,
    velocity: torch.Tensor,
    relative_acceleration: torch.Tensor,
    ground_acceleration: torch.Tensor,
    mass: torch.Tensor,
    damping: torch.Tensor,
    stiffness: torch.Tensor,
    influence: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return ``M u_ddot + C u_dot + K u + M Gamma a_g``."""

    if influence is None:
        influence = torch.ones(mass.shape[0], dtype=mass.dtype, device=mass.device)
    effective_load = ground_acceleration.reshape(-1, 1) * (mass @ influence).reshape(1, -1)
    return relative_acceleration @ mass.T + velocity @ damping.T + displacement @ stiffness.T + effective_load


def physics_loss(
    residual: torch.Tensor,
    mass: torch.Tensor,
    ground_acceleration: torch.Tensor,
    force_scale: torch.Tensor | float | None = None,
    eps: float = 1.0e-8,
) -> torch.Tensor:
    """Dimensionless mean-square equilibrium residual.

    STPIGL scales force residuals with a representative structural-force level.
    If that fixed scale is unavailable, the input inertia scale is used as a
    conservative fallback.
    """

    if force_scale is None:
        scale = torch.diag(mass).reshape(1, -1) * torch.sqrt(torch.mean(ground_acceleration.square()) + eps)
    else:
        scale = torch.as_tensor(force_scale, dtype=residual.dtype, device=residual.device)
    return torch.mean((residual / (scale + eps)).square())


def sparse_observation_loss(
    relative_acceleration: torch.Tensor,
    ground_acceleration: torch.Tensor,
    observed_absolute_acceleration: torch.Tensor,
    observed_dofs: torch.Tensor,
    influence: torch.Tensor | None = None,
) -> torch.Tensor:
    """Match predicted absolute acceleration at instrumented DOFs."""

    if influence is None:
        influence = torch.ones(relative_acceleration.shape[1], dtype=relative_acceleration.dtype, device=relative_acceleration.device)
    predicted = relative_acceleration[:, observed_dofs] + ground_acceleration.reshape(-1, 1) * influence[observed_dofs]
    channel_scale = torch.sqrt(torch.mean(observed_absolute_acceleration.square(), dim=0, keepdim=True)).clamp_min(1.0e-6)
    return torch.mean(((predicted - observed_absolute_acceleration) / channel_scale).square())


def displacement_observation_loss(
    displacement: torch.Tensor,
    observed_displacement: torch.Tensor,
    observed_dofs: torch.Tensor,
) -> torch.Tensor:
    """Scale-normalized sparse relative-displacement loss."""

    predicted = displacement[:, observed_dofs]
    channel_scale = torch.sqrt(torch.mean(observed_displacement.square(), dim=0, keepdim=True)).clamp_min(1.0e-7)
    return torch.mean(((predicted - observed_displacement) / channel_scale).square())


def natural_frequencies(mass: torch.Tensor, stiffness: torch.Tensor, n_modes: int | None = None) -> torch.Tensor:
    """Differentiable generalized eigenfrequencies for diagonal positive mass."""

    inverse_sqrt_mass = torch.diag(torch.diag(mass).clamp_min(1.0e-12).rsqrt())
    symmetric_operator = inverse_sqrt_mass @ stiffness @ inverse_sqrt_mass
    eigenvalues = torch.linalg.eigvalsh(0.5 * (symmetric_operator + symmetric_operator.T)).clamp_min(1.0e-12)
    frequencies = torch.sqrt(eigenvalues)
    return frequencies if n_modes is None else frequencies[:n_modes]


def modal_frequency_loss(
    mass: torch.Tensor,
    stiffness: torch.Tensor,
    target_frequencies: torch.Tensor,
) -> torch.Tensor:
    """Log-frequency loss, robust to the scale separation between structural modes."""

    target = target_frequencies.reshape(-1).to(dtype=mass.dtype, device=mass.device)
    predicted = natural_frequencies(mass, stiffness, target.numel())
    return torch.mean(torch.log(predicted / target.clamp_min(1.0e-12)).square())


def total_mass_loss(mass: torch.Tensor, target_total_mass: torch.Tensor | float) -> torch.Tensor:
    target = torch.as_tensor(target_total_mass, dtype=mass.dtype, device=mass.device).reshape(())
    return ((torch.trace(mass) - target) / target.clamp_min(1.0e-12)).square()


def graph_value_smoothness(mass_values: torch.Tensor, stiffness_values: torch.Tensor) -> torch.Tensor:
    """STPIGL value smoothness on adjacent floor-node and story-edge fields."""

    mass_log = torch.log(mass_values.clamp_min(1.0e-12))
    stiffness_log = torch.log(stiffness_values.clamp_min(1.0e-12))
    mass_term = torch.mean((mass_log[1:] - mass_log[:-1]).square()) if mass_log.numel() > 1 else mass_log.new_zeros(())
    stiffness_term = (
        torch.mean((stiffness_log[1:] - stiffness_log[:-1]).square())
        if stiffness_log.numel() > 1
        else stiffness_log.new_zeros(())
    )
    return mass_term + stiffness_term
