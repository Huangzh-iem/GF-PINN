"""Linear shear-building assembly and reference forward solver."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def incidence_matrix(n_dof: int) -> np.ndarray:
    """Return the story-to-floor incidence matrix for a fixed-base shear building."""

    if n_dof < 1:
        raise ValueError("n_dof must be positive")
    matrix = np.zeros((n_dof, n_dof), dtype=float)
    matrix[0, 0] = 1.0
    for story in range(1, n_dof):
        matrix[story, story - 1] = -1.0
        matrix[story, story] = 1.0
    return matrix


def assemble_story_matrix(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float).reshape(-1)
    incidence = incidence_matrix(values.size)
    return incidence.T @ np.diag(values) @ incidence


def fit_rayleigh_damping(mass: np.ndarray, stiffness: np.ndarray, zeta: float = 0.02) -> tuple[float, float]:
    """Fit Rayleigh coefficients to the first two modes."""

    eigenvalues = np.linalg.eigvals(np.linalg.solve(mass, stiffness))
    omega = np.sqrt(np.sort(np.maximum(np.real(eigenvalues), 1.0e-12)))
    if omega.size == 1:
        return 0.0, float(2.0 * zeta / omega[0])
    system = np.array(
        [[1.0 / (2.0 * omega[0]), omega[0] / 2.0], [1.0 / (2.0 * omega[1]), omega[1] / 2.0]]
    )
    alpha, beta = np.linalg.solve(system, np.full(2, float(zeta)))
    return float(max(alpha, 0.0)), float(max(beta, 0.0))


@dataclass(frozen=True)
class ShearBuilding:
    """Physical parameters of a fixed-base linear shear building."""

    mass_values: np.ndarray
    stiffness_values: np.ndarray
    damping_values: np.ndarray | None = None
    rayleigh_zeta: float = 0.02

    def __post_init__(self) -> None:
        mass = np.asarray(self.mass_values, dtype=float).reshape(-1)
        stiffness = np.asarray(self.stiffness_values, dtype=float).reshape(-1)
        if mass.size == 0 or mass.shape != stiffness.shape:
            raise ValueError("mass_values and stiffness_values must have the same nonzero length")
        if np.any(mass <= 0.0) or np.any(stiffness <= 0.0):
            raise ValueError("mass and stiffness values must be positive")
        if self.damping_values is not None:
            damping = np.asarray(self.damping_values, dtype=float).reshape(-1)
            if damping.shape != mass.shape or np.any(damping <= 0.0):
                raise ValueError("damping_values must be positive and match the number of DOFs")

    @property
    def dof(self) -> int:
        return int(np.asarray(self.mass_values).size)

    def matrices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mass = np.diag(np.asarray(self.mass_values, dtype=float))
        stiffness = assemble_story_matrix(np.asarray(self.stiffness_values, dtype=float))
        if self.damping_values is None:
            alpha, beta = fit_rayleigh_damping(mass, stiffness, self.rayleigh_zeta)
            damping = alpha * mass + beta * stiffness
        else:
            damping = assemble_story_matrix(np.asarray(self.damping_values, dtype=float))
        return mass, damping, stiffness


def simulate_response(time: np.ndarray, ground_acceleration: np.ndarray, building: ShearBuilding) -> dict[str, np.ndarray]:
    """Integrate relative structural response with fourth-order Runge--Kutta."""

    time = np.asarray(time, dtype=float).reshape(-1)
    ground = np.asarray(ground_acceleration, dtype=float).reshape(-1)
    if time.shape != ground.shape or time.size < 3 or np.any(np.diff(time) <= 0.0):
        raise ValueError("time and ground_acceleration must be equal-length, ordered one-dimensional arrays")
    mass, damping, stiffness = building.matrices()
    influence = np.ones(building.dof)
    displacement = np.zeros((time.size, building.dof))
    velocity = np.zeros_like(displacement)
    relative_acceleration = np.zeros_like(displacement)

    def acceleration(u: np.ndarray, v: np.ndarray, ag: float) -> np.ndarray:
        return np.linalg.solve(mass, -(damping @ v + stiffness @ u + mass @ influence * ag))

    def state_rate(state: np.ndarray, ag: float) -> np.ndarray:
        u, v = state[: building.dof], state[building.dof :]
        return np.concatenate((v, acceleration(u, v, ag)))

    state = np.zeros(2 * building.dof)
    relative_acceleration[0] = acceleration(state[: building.dof], state[building.dof :], ground[0])
    for index in range(1, time.size):
        step = time[index] - time[index - 1]
        ground_mid = 0.5 * (ground[index - 1] + ground[index])
        k1 = state_rate(state, ground[index - 1])
        k2 = state_rate(state + 0.5 * step * k1, ground_mid)
        k3 = state_rate(state + 0.5 * step * k2, ground_mid)
        k4 = state_rate(state + step * k3, ground[index])
        state += (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        displacement[index] = state[: building.dof]
        velocity[index] = state[building.dof :]
        relative_acceleration[index] = acceleration(displacement[index], velocity[index], ground[index])
    absolute_acceleration = relative_acceleration + ground[:, None] * influence[None, :]
    return {
        "time": time,
        "ground_acceleration": ground,
        "displacement": displacement,
        "velocity": velocity,
        "relative_acceleration": relative_acceleration,
        "absolute_acceleration": absolute_acceleration,
    }

