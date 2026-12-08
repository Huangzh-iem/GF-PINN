# GF-PINN V5

The V5 workflow estimates structural parameters from sparse absolute-acceleration measurements under known ground motion. A spectral graph network supplies the initial parameters and structural embedding. A causal Fourier decoder reconstructs the response, while a separate full-dynamics solver refines the physical parameters.

- `dynamics.py` implements shear-building coordinates, a first-order-hold solver, and the modal decoder.
- `spectral_graph.py` constructs frequency-band features and sensitivity-weighted graph relations.
- `run_v5.py` trains the estimator and decoder, adapts the response, and evaluates independent parameter refinement. `--ground-dir` points to the prescribed 0.02 s acceleration records in SI units (`G00`, `G01`, `G02`, `G03`, `G05`, `G06`, `G08`, and `G12`, stored as NumPy arrays).
- `run_ucla.py` evaluates sparse reconstruction and event transfer. `--data-dir` points to `Node_Map_and_Prior.csv` and the three preprocessed event archives.
- `run_protocols.py` evaluates observation noise, sensor placement, and parameter coordinates. `uncertainty.py` implements the linear-Gaussian interval calculation.
