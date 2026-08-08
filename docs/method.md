# GF-PINN method

GF-PINN is the known-input branch of STPIGL. The measured base acceleration is data, not a trainable variable. For relative displacement `u(t)`, the residual is

```text
r(t) = M u_ddot(t) + C u_dot(t) + K u(t) + M Gamma a_g(t).
```

The response network uses normalized time and deterministic Fourier features. Multiplication by normalized time squared enforces `u(0)=0` and `u_dot(0)=0`. Automatic differentiation provides velocity and relative acceleration.

Mass is attached to floor nodes, while story stiffness and damping are attached to graph edges. Positive physical values are obtained as bounded exponential corrections to their initial estimates. The incidence matrix deterministically assembles the structural matrices.

## Objective

The validated example minimizes

```text
L = 8 L_disp + 3 L_acc + L_physics
    + 1e-4 L_prior + 10 L_smooth
    + 100 L_total-mass + 50 L_modal.
```

`L_acc` compares absolute acceleration, `u_ddot + Gamma a_g`, at instrumented floors. `L_physics` uses a fixed representative structural-force scale formed from the initial mass/stiffness fields and observed response scales. This follows the STPIGL force-normalization strategy and prevents the equilibrium term from overwhelming response observations.

The total-mass loss requires independently available total mass. The modal loss uses measured or system-identified natural frequencies; the synthetic benchmark supplies its first three reference modes. Neither target is inferred from the unknown input.

## Training schedule

1. Response warm-up: optimize the Fourier response network while graph parameters are frozen.
2. Joint identification: update the response network and graph parameters, using a smaller learning rate for the identifier.
3. Optional L-BFGS: jointly refine both components when requested.

The default validated configuration uses 500 Adam epochs, a 150-epoch response warm-up, and an identifier learning rate equal to 10% of the response learning rate.

## Accuracy contract

The command below checks the built-in thresholds and exits nonzero if any criterion fails:

```bash
python -m gfpinn.examples.train_10dof --strict
```

The committed benchmark was run with 2% channel-wise Gaussian observation noise and five instrumented floors. Its metrics are stored in `benchmarks/validated_10dof_noise2.json`.
