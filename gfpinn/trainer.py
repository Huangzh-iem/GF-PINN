"""STPIGL-style staged trainer specialized to a known ground-motion input."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch

from .losses import (
    displacement_observation_loss,
    graph_value_smoothness,
    known_input_residual,
    modal_frequency_loss,
    physics_loss,
    sparse_observation_loss,
    total_mass_loss,
)
from .models import state_derivatives


@dataclass
class GFPINNConfig:
    """Training controls following the response-warmup design used by STPIGL."""

    epochs: int = 500
    response_warmup_epochs: int = 150
    response_learning_rate: float = 1.0e-3
    parameter_learning_rate_scale: float = 0.10
    displacement_weight: float = 8.0
    acceleration_weight: float = 3.0
    physics_weight: float = 1.0
    prior_weight: float = 1.0e-4
    smoothness_weight: float = 10.0
    total_mass_weight: float = 100.0
    modal_weight: float = 50.0
    gradient_clip: float = 1.0
    lbfgs_steps: int = 0
    print_every: int = 100


def _zero(device: torch.device) -> torch.Tensor:
    return torch.zeros((), dtype=torch.float32, device=device)


def train_gfpinn(
    response_model: torch.nn.Module,
    parameter_model: torch.nn.Module,
    time: np.ndarray,
    ground_acceleration: np.ndarray,
    observed_absolute_acceleration: np.ndarray,
    observed_dofs: np.ndarray,
    config: GFPINNConfig | None = None,
    *,
    observed_displacement: np.ndarray | None = None,
    target_modal_frequencies: np.ndarray | None = None,
    target_total_mass: float | None = None,
) -> dict[str, object]:
    """Train GF-PINN while treating ground acceleration as fixed measured data.

    The response network is trained first while graph parameters remain frozen.
    Parameter updates then start at a smaller learning rate, matching the stable
    identifier schedule of STPIGL. Total-mass and modal constraints are optional
    for real applications but enabled by the reference example.
    """

    config = config or GFPINNConfig()
    if config.epochs < 1 or not 0 <= config.response_warmup_epochs < config.epochs:
        raise ValueError("epochs must be positive and response_warmup_epochs must be in [0, epochs)")
    device = next(response_model.parameters()).device
    time_tensor = torch.as_tensor(np.asarray(time).reshape(-1, 1), dtype=torch.float32, device=device)
    ground = torch.as_tensor(np.asarray(ground_acceleration), dtype=torch.float32, device=device)
    acceleration_obs = torch.as_tensor(np.asarray(observed_absolute_acceleration), dtype=torch.float32, device=device)
    dofs = torch.as_tensor(np.asarray(observed_dofs), dtype=torch.long, device=device)
    displacement_obs = (
        None
        if observed_displacement is None
        else torch.as_tensor(np.asarray(observed_displacement), dtype=torch.float32, device=device)
    )
    modal_targets = (
        None
        if target_modal_frequencies is None
        else torch.as_tensor(np.asarray(target_modal_frequencies), dtype=torch.float32, device=device)
    )
    if time_tensor.shape[0] != ground.numel() or acceleration_obs.shape != (ground.numel(), dofs.numel()):
        raise ValueError("time, input, and sparse acceleration observations have inconsistent shapes")
    if displacement_obs is not None and displacement_obs.shape != acceleration_obs.shape:
        raise ValueError("sparse displacement and acceleration observations must have the same shape")
    if config.modal_weight > 0.0 and modal_targets is None:
        raise ValueError("target_modal_frequencies is required when modal_weight is nonzero")
    if config.total_mass_weight > 0.0 and target_total_mass is None:
        raise ValueError("target_total_mass is required when total_mass_weight is nonzero")

    displacement_scale = (
        torch.sqrt(torch.mean(displacement_obs.square())).detach()
        if displacement_obs is not None
        else torch.as_tensor(1.0e-4, dtype=torch.float32, device=device)
    )
    acceleration_scale = torch.sqrt(torch.mean(acceleration_obs.square())).detach()
    mass_reference = getattr(parameter_model, "mass_initial", torch.diag(parameter_model.matrices()[0]).detach())
    stiffness_reference = getattr(parameter_model, "stiffness_initial", torch.diag(parameter_model.matrices()[2]).detach())
    force_scale = (
        torch.mean(mass_reference) * acceleration_scale
        + torch.mean(stiffness_reference) * displacement_scale
    ).clamp_min(1.0)

    response_parameters = list(response_model.parameters())
    graph_parameters = list(parameter_model.parameters())
    optimizer = torch.optim.Adam(
        [
            {"params": response_parameters, "lr": config.response_learning_rate, "name": "response"},
            {
                "params": graph_parameters,
                "lr": 0.0,
                "base_lr": config.response_learning_rate * config.parameter_learning_rate_scale,
                "name": "identifier",
            },
        ]
    )
    history: list[dict[str, float | str]] = []

    def loss_terms() -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        displacement, velocity, relative_acceleration = state_derivatives(response_model, time_tensor)
        mass, damping, stiffness = parameter_model.matrices()
        mass_values, stiffness_values, _ = parameter_model.values()
        residual = known_input_residual(
            displacement, velocity, relative_acceleration, ground, mass, damping, stiffness
        )
        terms = {
            "displacement": (
                displacement_observation_loss(displacement, displacement_obs, dofs)
                if displacement_obs is not None
                else _zero(device)
            ),
            "acceleration": sparse_observation_loss(
                relative_acceleration, ground, acceleration_obs, dofs
            ),
            "physics": physics_loss(residual, mass, ground, force_scale=force_scale),
            "prior": parameter_model.prior_loss(),
            "smoothness": graph_value_smoothness(mass_values, stiffness_values),
            "total_mass": (
                total_mass_loss(mass, target_total_mass) if target_total_mass is not None else _zero(device)
            ),
            "modal": (
                modal_frequency_loss(mass, stiffness, modal_targets) if modal_targets is not None else _zero(device)
            ),
        }
        total = (
            config.displacement_weight * terms["displacement"]
            + config.acceleration_weight * terms["acceleration"]
            + config.physics_weight * terms["physics"]
            + config.prior_weight * terms["prior"]
            + config.smoothness_weight * terms["smoothness"]
            + config.total_mass_weight * terms["total_mass"]
            + config.modal_weight * terms["modal"]
        )
        return total, terms

    for epoch in range(1, config.epochs + 1):
        stage = "response_warmup" if epoch <= config.response_warmup_epochs else "joint_identification"
        identifier_group = optimizer.param_groups[1]
        identifier_group["lr"] = 0.0 if stage == "response_warmup" else identifier_group["base_lr"]
        optimizer.zero_grad(set_to_none=True)
        total, terms = loss_terms()
        total.backward()
        if config.gradient_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(response_parameters + graph_parameters, config.gradient_clip)
        optimizer.step()
        if epoch == 1 or epoch == config.response_warmup_epochs or epoch % config.print_every == 0 or epoch == config.epochs:
            row: dict[str, float | str] = {
                "epoch": float(epoch),
                "stage": stage,
                "total": float(total.detach().cpu()),
                **{name: float(value.detach().cpu()) for name, value in terms.items()},
                "identifier_lr": float(identifier_group["lr"]),
            }
            history.append(row)
            print(
                f"epoch={epoch:05d} stage={stage:20s} total={row['total']:.4e} "
                f"obs_u={row['displacement']:.3e} obs_a={row['acceleration']:.3e} "
                f"physics={row['physics']:.3e} modal={row['modal']:.3e}"
            )

    if config.lbfgs_steps > 0:
        optimizer_lbfgs = torch.optim.LBFGS(
            response_parameters + graph_parameters,
            lr=0.5,
            max_iter=config.lbfgs_steps,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            optimizer_lbfgs.zero_grad(set_to_none=True)
            total, _ = loss_terms()
            total.backward()
            return total

        optimizer_lbfgs.step(closure)

    displacement, velocity, relative_acceleration = state_derivatives(response_model, time_tensor)
    mass_values, stiffness_values, damping_values = parameter_model.values()
    mass, _, stiffness = parameter_model.matrices()
    absolute_acceleration = relative_acceleration + ground.reshape(-1, 1)
    from .losses import natural_frequencies

    return {
        "config": asdict(config),
        "history": history,
        "displacement": displacement.detach().cpu().numpy(),
        "velocity": velocity.detach().cpu().numpy(),
        "relative_acceleration": relative_acceleration.detach().cpu().numpy(),
        "absolute_acceleration": absolute_acceleration.detach().cpu().numpy(),
        "mass_values": mass_values.detach().cpu().numpy(),
        "stiffness_values": stiffness_values.detach().cpu().numpy(),
        "damping_values": damping_values.detach().cpu().numpy(),
        "modal_frequencies": natural_frequencies(mass, stiffness).detach().cpu().numpy(),
    }
