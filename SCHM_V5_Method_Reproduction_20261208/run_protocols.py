"""Matched layouts/noise checks and an independent 29-coordinate uncertainty benchmark."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dynamics import Chart, FourierDecoder, full_response
from run_v5 import adapt, infer, mape, npa, r2, refine, write
from spectral_graph import DT, Case, Event, SpectralGraph, make_cases, records

LAYOUTS = {2: (0, 9), 3: (0, 4, 9), 4: (0, 3, 6, 9), 5: (0, 2, 4, 6, 9)}
DESIGN = {
    "distributed": LAYOUTS[4],
    "staggered": (0, 2, 5, 8),
    "clustered": (0, 1, 2, 3),
}


def conditions(mode):
    if mode == "noise":
        return [(f"noise_{p:02d}", p, LAYOUTS[4]) for p in (0, 5, 10, 15)]
    if mode == "sensors":
        return [(f"count_{n}", 5, LAYOUTS[n]) for n in (2, 3, 4, 5)]
    return [(name, 5, layout) for name, layout in DESIGN.items()]


def uncertainty(out, seed):
    from uncertainty import calc

    samples = calc(seed)
    rows = [
        [
            round(float(value), precision)
            for value, precision in zip(row, (2, 1, 1), strict=True)
        ]
        for row in samples
    ]
    write(out, {"seed": seed, "rows": rows})


def coordinates(device, bank):
    tensor = lambda x: torch.as_tensor(x, device=device, dtype=torch.float64)
    g = tensor(bank["G12"][:240])
    mass = tensor(np.full(10, 1000.0))
    stiff = tensor(np.full(10, 2.0e6))
    damping = tensor(np.full(10, 1.0e4))
    zero_data = {}
    for case, mode, damp, dim in (
        ("I", "scale_normalized", damping, 29),
        ("II", "total", damping, 29),
        ("III", "total", damping, 29),
        ("IV", "fixed", damping, 20),
        ("V", "rayleigh", tensor((0.6, 0.00024)), 12),
    ):
        chart = Chart(mass, stiff, damp, mode)
        assert chart.dim == dim
        z = tensor(np.linspace(-0.07, 0.06, chart.dim))
        ref = full_response(chart, z[None], g, DT)[0]
        x = chart.physical(z)
        torch.testing.assert_close(x[0].sum(), mass.sum())
        assert all(bool((p > 0).all()) for p in x)
        point = {
            "coordinate_dimension": dim,
            "positive": True,
            "mass_sum": float(x[0].sum()),
            "reporting": "scale normalized" if case == "I" else "external mass scale",
        }
        if case == "III":
            m, k, _ = chart.matrix(z)
            w = torch.linalg.eigvalsh(m.rsqrt()[:, None] * k * m.rsqrt()).sqrt()
            sensors = torch.tensor((0, 3, 6, 9), device=device)
            event = Event(
                g,
                ref[:, 2, sensors],
                sensors,
                ref[:, 2, sensors].std(0) * 0.05,
                ref,
                "G12",
            )
            probe = Case(case, chart, z, [event])
            _, info = refine(probe, torch.zeros_like(z), 4, freq_target=npa(w[:2]))
            point.update(additional_modal_frequencies=2, refinement=info)
        zero_data[case] = point
    return zero_data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoints", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--ground-dir",
        type=Path,
        required=True,
        help="Directory containing the ground-motion inputs.",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--online", type=int, default=15)
    p.add_argument("--map-budget", type=int, default=4)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    cfg = json.loads((args.checkpoints / "config.json").read_text(encoding="utf-8"))
    bank = records(args.ground_dir)
    uncertainty(args.out / "table9.json", cfg["seed"])
    write(args.out / "coordinate_cases.json", coordinates(args.device, bank))
    graph = SpectralGraph().to(args.device)
    graph.load_state_dict(
        torch.load(
            args.checkpoints / "graph_full.pt", weights_only=True, map_location="cpu"
        )
    )
    graph.eval().requires_grad_(False)
    checkpoint = torch.load(
        args.checkpoints / "decoder.pt", weights_only=True, map_location="cpu"
    )
    decoder = FourierDecoder(cfg["seed"]).to(args.device, dtype=torch.float64)
    decoder.load_state_dict(checkpoint["model"])
    decoder.eval().requires_grad_(False)
    # Nominally independent development structures, no calibration to target metrics.
    cases = make_cases("test", 2, cfg["seed"], args.device, bank, 768)
    selected = [cases[k] for k in (1, 7, 11)]
    rng = np.random.default_rng(cfg["seed"])
    results = []
    for case in selected:
        original = case.events[0]
        noise = torch.as_tensor(
            rng.standard_normal(original.reference[:, 2, :].shape),
            device=args.device,
            dtype=torch.float64,
        )
        computed = {}
        for family in ("noise", "sensors", "layout"):
            for condition, level, locations in conditions(family):
                key = level, locations
                if key not in computed:
                    idx = torch.tensor(locations, device=args.device)
                    truth = original.reference[:, 2, idx]
                    sig = truth.std(0, unbiased=False).clamp_min(1e-8)
                    observation = truth + (level / 100) * sig * noise[:, idx]
                    e = Event(
                        original.g,
                        observation,
                        idx,
                        0.05 * sig,
                        original.reference,
                        original.name,
                    )
                    scoped = Case(case.name, case.chart, case.truth, [e])
                    estimate, embedding = infer(graph, scoped)
                    prediction, res, _ = adapt(
                        scoped,
                        e,
                        decoder,
                        estimate,
                        embedding,
                        checkpoint["a_ref"],
                        args.online,
                    )
                    hidden = np.setdiff1d(np.arange(case.chart.n), locations)
                    r = npa(
                        r2(
                            original.reference[:, :, hidden],
                            prediction[:, :, hidden],
                            (0, 2),
                        )
                    )
                    fitted, history = refine(scoped, estimate, args.map_budget)
                    kerror = mape(case.chart, fitted, case.truth)[1]
                    computed[key] = {
                        "withheld_R2": r.tolist(),
                        "stage_C_K_MAPE": kerror,
                        "joint_pass": bool(kerror <= 8 and r[2] >= 0.92),
                        "optimization": history,
                    }
                results.append(
                    dict(
                        case=case.name,
                        record=original.name,
                        group=family,
                        condition=condition,
                        noise_percent=level,
                        sensors=[i + 1 for i in locations],
                        **computed[key],
                    )
                )
        print("Sensitivity", case.name, flush=True)
        write(args.out / "case_results.json", results)
    summary = {}
    for group, condition in {(r["group"], r["condition"]) for r in results}:
        rows = [
            r for r in results if r["group"] == group and r["condition"] == condition
        ]
        summary[f"{group}/{condition}"] = {
            "n": len(rows),
            "K_MAPE_pct": float(np.mean([r["stage_C_K_MAPE"] for r in rows])),
            "withheld_R2_UVA": np.mean(
                [r["withheld_R2"] for r in rows], axis=0
            ).tolist(),
            "joint_pass_rate_pct": 100
            * float(np.mean([r["joint_pass"] for r in rows])),
        }
    write(args.out / "summary.json", summary)


if __name__ == "__main__":
    main()
