from __future__ import annotations

import unittest

import torch

from gfpinn.losses import graph_value_smoothness, modal_frequency_loss, natural_frequencies, total_mass_loss


class StructuralConstraintTests(unittest.TestCase):
    def setUp(self) -> None:
        self.mass = torch.diag(torch.tensor([2.0, 2.0, 2.0]))
        incidence = torch.tensor([[1.0, 0.0, 0.0], [-1.0, 1.0, 0.0], [0.0, -1.0, 1.0]])
        self.stiffness_values = torch.tensor([10.0, 10.0, 10.0])
        self.stiffness = incidence.T @ torch.diag(self.stiffness_values) @ incidence

    def test_total_mass_loss_is_zero_at_target(self) -> None:
        self.assertAlmostEqual(float(total_mass_loss(self.mass, 6.0)), 0.0, places=7)
        self.assertGreater(float(total_mass_loss(self.mass, 5.0)), 0.0)

    def test_modal_loss_is_zero_for_matching_spectrum(self) -> None:
        target = natural_frequencies(self.mass, self.stiffness, 2).detach()
        self.assertAlmostEqual(float(modal_frequency_loss(self.mass, self.stiffness, target)), 0.0, places=7)
        self.assertGreater(float(modal_frequency_loss(self.mass, 1.2 * self.stiffness, target)), 0.0)

    def test_value_smoothness_prefers_uniform_story_fields(self) -> None:
        uniform = graph_value_smoothness(torch.ones(3), torch.ones(3))
        nonuniform = graph_value_smoothness(torch.tensor([1.0, 1.2, 0.8]), torch.tensor([1.0, 0.7, 1.3]))
        self.assertAlmostEqual(float(uniform), 0.0, places=7)
        self.assertGreater(float(nonuniform), float(uniform))


if __name__ == "__main__":
    unittest.main()
