# GF-PINN

GF-PINN is the **known-input branch of STPIGL** for structural dynamics. It combines a continuous-time Fourier response network, a typed node-edge graph parameterization, and the governing equation of motion. Measured ground acceleration is supplied directly and is never inferred or optimized.

## Method scope

For a base-excited structure, GF-PINN enforces

```text
M u_ddot(t) + C u_dot(t) + K u(t) + M Gamma a_g(t) = 0.
```

The network reconstructs relative response, while the graph module updates positive mass and story-stiffness fields around their initial values. Sparse displacement and absolute-acceleration observations are used together. Total mass and measured modal frequencies provide global structural constraints.

This repository intentionally excludes unknown-input recovery, projection-based input elimination, Kalman filtering/smoothing, and joint input inversion.

## Repository layout

```text
GF-PINN/
|-- gfpinn/
|   |-- data.py          # known inputs and sparse sensors
|   |-- structures.py    # M/C/K assembly and RK4 reference solver
|   |-- models.py        # Fourier response net and graph parameter net
|   |-- losses.py        # observations, physics, mass, and modal losses
|   |-- trainer.py       # response warm-up and joint identification
|   |-- metrics.py
|   `-- examples/train_10dof.py
|-- configs/             # validated experiment settings
|-- benchmarks/          # committed accuracy record
|-- docs/method.md       # equations, losses, and training schedule
|-- tests/
|-- pyproject.toml
`-- requirements.txt
```

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Run the dependency-light core tests:

```bash
python -m unittest discover -s tests -v
```

## Quick start and accuracy check

```bash
python -m gfpinn.examples.train_10dof --strict
```

The `--strict` flag exits nonzero if any accuracy criterion fails. A short interface smoke test is:

```bash
python -m gfpinn.examples.train_10dof --epochs 4 --warmup-epochs 1 --duration 0.2 --dt 0.02 --output outputs/smoke
```

Generated configurations, histories, parameter tables, predictions, and plots are written under `outputs/` and ignored by Git.

## Validated accuracy

The committed CPU benchmark uses five instrumented floors and 2% channel-wise Gaussian noise. With seed 2026, 500 Adam epochs, and a 150-epoch response warm-up, it obtained:

| Metric | Result | Acceptance |
|---|---:|---:|
| Displacement R2 | 0.9952 | >= 0.95 |
| Absolute-acceleration R2 | 0.9586 | >= 0.90 |
| Mass MARE | 1.43% | <= 5% |
| Stiffness MARE | 1.04% | <= 5% |
| First-three-mode MARE | 0.09% | <= 2% |

See `benchmarks/validated_10dof_noise2.json` and `docs/method.md` for the exact configuration and formulation.

## Using measured ground motion

`gfpinn.data.load_ground_motion` accepts either a single acceleration column (pass `dt`) or two columns containing time and acceleration.

```python
from gfpinn.data import load_ground_motion

time, ground_acceleration = load_ground_motion("record.csv")
```

The public trainer requires `ground_acceleration` explicitly. Total mass and modal targets must come from independent structural records or system identification in real applications.

## Reproducibility notes

- The example uses a fixed random seed.
- The architecture exactly enforces `u(0)=0` and `u_dot(0)=0`.
- Bounded log corrections keep graph parameters positive.
- Graph parameters remain frozen during response warm-up, then use a smaller learning rate.
- Training on GPU may show small nondeterministic differences across hardware and PyTorch versions.

## Spectral-graph initializer and modal decoder

The [V5 implementation](SCHM_V5_Method_Reproduction_20261208/README.md) uses sensitivity features for parameter initialization and a causal modal decoder for response reconstruction. Its response adaptation and full-dynamics refinement are independent.
