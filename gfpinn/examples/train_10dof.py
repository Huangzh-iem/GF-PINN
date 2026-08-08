"""Train the known-input 10-DOF GF-PINN demonstration."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from gfpinn import DEVICE, FourierResponseNet, GFPINNConfig, GraphParameterNet, ShearBuilding
from gfpinn import incidence_matrix, seed_everything, simulate_response, train_gfpinn
from gfpinn.data import sparse_response_observations, synthetic_ground_motion
from gfpinn.metrics import mean_absolute_relative_error, r2_score
from gfpinn.losses import natural_frequencies


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--warmup-epochs", type=int, default=150)
    parser.add_argument("--lbfgs-steps", type=int, default=0)
    parser.add_argument("--noise", type=float, default=0.02, help="sensor noise / channel standard deviation")
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, default=Path("outputs/10dof"))
    parser.add_argument("--strict", action="store_true", help="return a nonzero exit code when accuracy thresholds fail")
    return parser.parse_args()


def save_results(output: Path, time: np.ndarray, reference: dict[str, np.ndarray], result: dict[str, object], summary: dict[str, float]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output / "config.json").write_text(json.dumps(result["config"], indent=2), encoding="utf-8")
    with (output / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        fieldnames = list(result["history"][0]) if result["history"] else []
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(result["history"])
    with (output / "identified_parameters.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["story", "mass_true", "mass_identified", "stiffness_true", "stiffness_identified"])
        for index, (m_true, m_hat, k_true, k_hat) in enumerate(
            zip(reference["mass_values"], result["mass_values"], reference["stiffness_values"], result["stiffness_values"]),
            start=1,
        ):
            writer.writerow([index, m_true, m_hat, k_true, k_hat])
    np.savez_compressed(
        output / "predictions.npz",
        time=time,
        ground_acceleration=reference["ground_acceleration"],
        reference_absolute_acceleration=reference["absolute_acceleration"],
        predicted_absolute_acceleration=result["absolute_acceleration"],
        predicted_displacement=result["displacement"],
        mass_values=result["mass_values"],
        stiffness_values=result["stiffness_values"],
        damping_values=result["damping_values"],
    )
    figure, axis = plt.subplots(figsize=(8.0, 3.4))
    axis.plot(time, reference["absolute_acceleration"][:, -1], label="reference", linewidth=1.2)
    axis.plot(time, result["absolute_acceleration"][:, -1], label="GF-PINN", linewidth=1.0)
    axis.set(xlabel="Time (s)", ylabel="Top-floor acceleration", title="Known-input GF-PINN")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output / "top_floor_acceleration.png", dpi=180)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    dof = 10
    time = np.arange(0.0, args.duration + 0.5 * args.dt, args.dt)
    ground = synthetic_ground_motion(time, pga=2.5)
    mass_true = np.full(dof, 1.0e3)
    stiffness_true = np.full(dof, 2.0e6)
    damping_true = np.full(dof, 1.0e4)
    reference = simulate_response(time, ground, ShearBuilding(mass_true, stiffness_true, damping_true))
    reference["mass_values"] = mass_true
    reference["stiffness_values"] = stiffness_true
    observations = sparse_response_observations(
        reference["displacement"], reference["absolute_acceleration"], [0, 2, 4, 6, 9], args.noise, args.seed
    )

    mass_initial = mass_true * np.array([1.20, 0.84, 1.12, 0.91, 1.08, 0.94, 1.16, 0.88, 1.06, 0.93])
    stiffness_initial = stiffness_true * np.array([0.72, 1.25, 0.83, 1.18, 0.88, 1.14, 0.79, 1.21, 0.86, 1.09])
    true_mass_matrix, _, true_stiffness_matrix = ShearBuilding(mass_true, stiffness_true, damping_true).matrices()
    target_modes = natural_frequencies(
        torch.as_tensor(true_mass_matrix, dtype=torch.float32),
        torch.as_tensor(true_stiffness_matrix, dtype=torch.float32),
        3,
    ).numpy()

    incidence = torch.as_tensor(incidence_matrix(dof), dtype=torch.float32, device=DEVICE)
    parameter_model = GraphParameterNet(
        incidence,
        torch.as_tensor(mass_initial, device=DEVICE),
        torch.as_tensor(stiffness_initial, device=DEVICE),
        torch.as_tensor(damping_true, device=DEVICE),
        train_damping=False,
    ).to(DEVICE)
    response_model = FourierResponseNet(
        dof,
        hidden_dim=96,
        depth=4,
        frequencies=(1.0, 2.0, 4.0, 8.0, 12.0, 16.0),
        time_scale=float(time[-1]),
        output_scale=max(float(np.max(np.abs(observations["displacement"]))), 1.0e-5),
    ).to(DEVICE)
    result = train_gfpinn(
        response_model,
        parameter_model,
        time,
        ground,
        observations["absolute_acceleration"],
        observations["observed_dofs"],
        GFPINNConfig(
            epochs=args.epochs,
            response_warmup_epochs=args.warmup_epochs,
            response_learning_rate=args.lr,
            lbfgs_steps=args.lbfgs_steps,
        ),
        observed_displacement=observations["displacement"],
        target_modal_frequencies=target_modes,
        target_total_mass=float(np.sum(mass_true)),
    )
    summary = {
        "displacement_r2": r2_score(reference["displacement"], result["displacement"]),
        "absolute_acceleration_r2": r2_score(reference["absolute_acceleration"], result["absolute_acceleration"]),
        "mass_mare_percent": 100.0 * mean_absolute_relative_error(mass_true, result["mass_values"]),
        "stiffness_mare_percent": 100.0 * mean_absolute_relative_error(stiffness_true, result["stiffness_values"]),
        "first_three_modal_mare_percent": 100.0
        * mean_absolute_relative_error(target_modes, result["modal_frequencies"][:3]),
    }
    summary["accuracy_pass"] = bool(
        summary["displacement_r2"] >= 0.95
        and summary["absolute_acceleration_r2"] >= 0.90
        and summary["mass_mare_percent"] <= 5.0
        and summary["stiffness_mare_percent"] <= 5.0
        and summary["first_three_modal_mare_percent"] <= 2.0
    )
    save_results(args.output, time, reference, result, summary)
    print(json.dumps(summary, indent=2))
    print(f"Results written to {args.output.resolve()}")
    if args.strict and not summary["accuracy_pass"]:
        raise SystemExit("GF-PINN accuracy thresholds were not met")


if __name__ == "__main__":
    main()
