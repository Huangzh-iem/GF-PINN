from __future__ import annotations

import numpy as np
import torch
import unittest

from gfpinn.losses import known_input_residual
from gfpinn.models import FourierResponseNet, GraphParameterNet, state_derivatives
from gfpinn.structures import ShearBuilding, incidence_matrix, simulate_response


class CorePhysicsTests(unittest.TestCase):
    def test_incidence_assembly_is_symmetric_positive_definite(self) -> None:
        building = ShearBuilding(np.array([2.0, 3.0, 4.0]), np.array([10.0, 11.0, 12.0]), np.ones(3))
        mass, damping, stiffness = building.matrices()
        self.assertTrue(np.allclose(mass, mass.T))
        self.assertTrue(np.allclose(damping, damping.T))
        self.assertTrue(np.allclose(stiffness, stiffness.T))
        self.assertGreater(np.min(np.linalg.eigvalsh(stiffness)), 0.0)

    def test_forward_solver_starts_from_zero_absolute_acceleration(self) -> None:
        time = np.linspace(0.0, 0.2, 21)
        ground = np.sin(time)
        result = simulate_response(time, ground, ShearBuilding(np.ones(2), 20.0 * np.ones(2), np.ones(2)))
        self.assertEqual(result["absolute_acceleration"].shape, (21, 2))
        self.assertTrue(np.allclose(result["absolute_acceleration"][0], 0.0))
        self.assertTrue(np.isfinite(result["absolute_acceleration"]).all())

    def test_fourier_network_enforces_zero_initial_conditions(self) -> None:
        model = FourierResponseNet(2, hidden_dim=8, depth=1, time_scale=1.0)
        time = torch.tensor([[0.0], [0.1]], requires_grad=True)
        displacement, velocity, acceleration = state_derivatives(model, time)
        self.assertTrue(torch.allclose(displacement[0], torch.zeros(2), atol=1.0e-7))
        self.assertTrue(torch.allclose(velocity[0], torch.zeros(2), atol=1.0e-7))
        self.assertEqual(acceleration.shape, displacement.shape)

    def test_known_input_equilibrium_sign_convention(self) -> None:
        mass = torch.eye(2)
        damping = torch.zeros((2, 2))
        stiffness = torch.zeros((2, 2))
        ground = torch.tensor([1.0, -2.0])
        relative_acceleration = -ground[:, None].repeat(1, 2)
        zeros = torch.zeros_like(relative_acceleration)
        residual = known_input_residual(zeros, zeros, relative_acceleration, ground, mass, damping, stiffness)
        self.assertTrue(torch.allclose(residual, torch.zeros_like(residual)))

    def test_graph_parameter_initialization_returns_initial_values(self) -> None:
        incidence = torch.tensor(incidence_matrix(3), dtype=torch.float32)
        model = GraphParameterNet(incidence, torch.ones(3), 2.0 * torch.ones(3), 0.1 * torch.ones(3))
        mass, stiffness, damping = model.values()
        self.assertTrue(torch.allclose(mass, torch.ones(3)))
        self.assertTrue(torch.allclose(stiffness, 2.0 * torch.ones(3)))
        self.assertTrue(torch.allclose(damping, 0.1 * torch.ones(3)))


if __name__ == "__main__":
    unittest.main()
