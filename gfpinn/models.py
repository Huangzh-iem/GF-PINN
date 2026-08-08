"""Fourier response network and typed node-edge graph parameter model."""

from __future__ import annotations

import math

import torch
from torch import nn


class FourierResponseNet(nn.Module):
    """Continuous-time relative-displacement model with hard zero initial state."""

    def __init__(
        self,
        dof: int,
        hidden_dim: int = 96,
        depth: int = 4,
        frequencies: tuple[float, ...] = (7.0,),
        time_scale: float = 1.0,
        output_scale: float = 0.05,
    ) -> None:
        super().__init__()
        if dof < 1 or depth < 1 or time_scale <= 0.0:
            raise ValueError("dof, depth, and time_scale must be positive")
        self.dof = int(dof)
        self.frequencies = tuple(float(value) for value in frequencies)
        self.time_scale = float(time_scale)
        self.output_scale = float(output_scale)
        width = 1 + 2 * len(self.frequencies)
        layers: list[nn.Module] = []
        for _ in range(depth):
            layers.extend((nn.Linear(width, hidden_dim), nn.Tanh()))
            width = hidden_dim
        layers.append(nn.Linear(width, self.dof))
        self.network = nn.Sequential(*layers)

    def features(self, time: torch.Tensor) -> torch.Tensor:
        tau = time / self.time_scale
        columns = [tau]
        for frequency in self.frequencies:
            phase = 2.0 * math.pi * frequency * tau
            columns.extend((torch.sin(phase), torch.cos(phase)))
        return torch.cat(columns, dim=-1)

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        tau = time / self.time_scale
        return tau.square() * self.network(self.features(time)) * self.output_scale


def state_derivatives(model: nn.Module, time: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate displacement and its first two time derivatives."""

    if not time.requires_grad:
        time = time.detach().clone().requires_grad_(True)
    displacement = model(time)
    velocities: list[torch.Tensor] = []
    accelerations: list[torch.Tensor] = []
    for dof in range(displacement.shape[1]):
        velocity = torch.autograd.grad(
            displacement[:, dof : dof + 1],
            time,
            grad_outputs=torch.ones_like(displacement[:, dof : dof + 1]),
            create_graph=True,
        )[0]
        acceleration = torch.autograd.grad(
            velocity,
            time,
            grad_outputs=torch.ones_like(velocity),
            create_graph=True,
        )[0]
        velocities.append(velocity)
        accelerations.append(acceleration)
    return displacement, torch.cat(velocities, dim=1), torch.cat(accelerations, dim=1)


class GraphParameterNet(nn.Module):
    """Positive mass/stiffness/damping fields generated on a typed structural graph."""

    def __init__(
        self,
        incidence: torch.Tensor,
        mass_initial: torch.Tensor,
        stiffness_initial: torch.Tensor,
        damping_initial: torch.Tensor,
        hidden_dim: int = 32,
        message_steps: int = 2,
        log_bound: float = 0.40,
        train_mass: bool = True,
        train_stiffness: bool = True,
        train_damping: bool = False,
    ) -> None:
        super().__init__()
        incidence = incidence.float()
        mass_initial = mass_initial.float().reshape(-1)
        stiffness_initial = stiffness_initial.float().reshape(-1)
        damping_initial = damping_initial.float().reshape(-1)
        if incidence.shape != (stiffness_initial.numel(), mass_initial.numel()):
            raise ValueError("incidence shape must be [story edges, floor nodes]")
        if damping_initial.shape != stiffness_initial.shape:
            raise ValueError("damping and stiffness must define the same story edges")
        if torch.any(mass_initial <= 0) or torch.any(stiffness_initial <= 0) or torch.any(damping_initial <= 0):
            raise ValueError("initial physical parameters must be positive")
        self.register_buffer("incidence", incidence)
        self.register_buffer("mass_initial", mass_initial)
        self.register_buffer("stiffness_initial", stiffness_initial)
        self.register_buffer("damping_initial", damping_initial)
        self.message_steps = int(message_steps)
        self.log_bound = float(log_bound)
        self.train_mass = bool(train_mass)
        self.train_stiffness = bool(train_stiffness)
        self.train_damping = bool(train_damping)

        self.node_embedding = nn.Parameter(torch.zeros(mass_initial.numel(), hidden_dim))
        self.edge_embedding = nn.Parameter(torch.zeros(stiffness_initial.numel(), hidden_dim))
        self.node_update = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, hidden_dim))
        self.edge_update = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, hidden_dim))
        self.mass_head = nn.Linear(hidden_dim, 1)
        self.stiffness_head = nn.Linear(hidden_dim, 1)
        self.damping_head = nn.Linear(hidden_dim, 1)
        for head in (self.mass_head, self.stiffness_head, self.damping_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def _latent_fields(self) -> tuple[torch.Tensor, torch.Tensor]:
        nodes, edges = self.node_embedding, self.edge_embedding
        adjacency = self.incidence.abs()
        for _ in range(self.message_steps):
            edge_message = adjacency @ nodes / adjacency.sum(dim=1, keepdim=True).clamp_min(1.0)
            edges = edges + self.edge_update(torch.cat((edges, edge_message), dim=1))
            node_message = adjacency.T @ edges / adjacency.T.sum(dim=1, keepdim=True).clamp_min(1.0)
            nodes = nodes + self.node_update(torch.cat((nodes, node_message), dim=1))
        return nodes, edges

    def values(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nodes, edges = self._latent_fields()
        zero_mass = torch.zeros_like(self.mass_initial)
        zero_edge = torch.zeros_like(self.stiffness_initial)
        mass_delta = self.log_bound * torch.tanh(self.mass_head(nodes).squeeze(-1)) if self.train_mass else zero_mass
        stiffness_delta = self.log_bound * torch.tanh(self.stiffness_head(edges).squeeze(-1)) if self.train_stiffness else zero_edge
        damping_delta = self.log_bound * torch.tanh(self.damping_head(edges).squeeze(-1)) if self.train_damping else zero_edge
        return (
            self.mass_initial * torch.exp(mass_delta),
            self.stiffness_initial * torch.exp(stiffness_delta),
            self.damping_initial * torch.exp(damping_delta),
        )

    def matrices(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mass_values, stiffness_values, damping_values = self.values()
        mass = torch.diag(mass_values)
        stiffness = self.incidence.T @ torch.diag(stiffness_values) @ self.incidence
        damping = self.incidence.T @ torch.diag(damping_values) @ self.incidence
        return mass, damping, stiffness

    def prior_loss(self) -> torch.Tensor:
        mass, stiffness, damping = self.values()
        loss = torch.zeros((), device=mass.device)
        if self.train_mass:
            loss = loss + torch.mean(torch.log(mass / self.mass_initial).square())
        if self.train_stiffness:
            loss = loss + torch.mean(torch.log(stiffness / self.stiffness_initial).square())
        if self.train_damping:
            loss = loss + 0.5 * torch.mean(torch.log(damping / self.damping_initial).square())
        return loss

    def log_scales(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return bounded corrections relative to the supplied initial fields."""

        mass, stiffness, damping = self.values()
        return (
            torch.log(mass / self.mass_initial),
            torch.log(stiffness / self.stiffness_initial),
            torch.log(damping / self.damping_initial),
        )
