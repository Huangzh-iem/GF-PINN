"""Actual UCLA waveform scoring with source-event and target-observation separation."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from dynamics import Chart, FourierDecoder, full_response
from run_v5 import adapt, infer, npa, r2, refine, write
from spectral_graph import DT, Case, Event, SpectralGraph

IDS = ("HectorMine1999", "38457583", "38457703")
NAMES = ("Hector Mine", "Searles Valley", "Little Lake")


def field_cases(archive: Path, device: str):
    def t(a):
        return torch.as_tensor(a, device=device, dtype=torch.float64)

    with (archive / "Node_Map_and_Prior.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        lines = list(csv.DictReader(stream))
    floors = np.array([int(x["physical_floor"]) for x in lines])
    elevation = np.array([float(x["elevation_m"]) for x in lines])
    mass = t([float(x["m_per_engineering_reference_kg"]) for x in lines])
    stiff = t([float(x["nominal_k_from_engineering_reference_N_m"]) for x in lines])
    omega = np.array((0.467, 1.488)) * 2 * np.pi
    alpha, beta = np.linalg.solve(
        np.column_stack((1 / omega, omega)), 2 * np.array((0.048, 0.054))
    )
    chart = Chart(mass, stiff, t((alpha, beta)), mode="rayleigh")
    z0 = mass.new_zeros(chart.dim)
    events = []
    details = []
    for name, id in zip(NAMES, IDS, strict=True):
        with np.load(archive / f"{id}.npz", allow_pickle=False) as z:
            available = z["floors"]
            fit = z["observed"]
            withheld = z["held"]
            g = t(z["input_g"])
            time = z["time"]
            np.testing.assert_allclose(np.diff(time), DT, atol=2e-9)
            mask = torch.as_tensor(z["scored"], device=device, dtype=torch.bool)
            sensors = torch.as_tensor(np.searchsorted(floors, fit), device=device)
            data = t(z["accelerations_measured"])
            observed = data[:, np.searchsorted(available, fit)]
            nominal = full_response(chart, z0[None], g, DT)[0, :, 2, sensors]
            sig = 0.05 * nominal[mask].std(0, unbiased=False).clamp_min(
                max(0.05 * float(g.std()), 1e-8)
            )
            assert not set(fit) & set(withheld)
            # Withheld observations stay outside Event and never enter the solver.
            events.append(Event(g, observed, sensors, sig, None, name, mask))
            details.append(
                dict(
                    floors=available.tolist(),
                    observed=fit.tolist(),
                    withheld=withheld.tolist(),
                    measured=data,
                    time=time.tolist(),
                    elevation=elevation,
                )
            )
    return chart, events, details


def interpolate(event, detail):
    available = np.array(detail["floors"])
    loc = detail["elevation"][available - 2]
    obs_loc = detail["elevation"][np.array(detail["observed"]) - 2]
    values = npa(event.observed)
    right = np.searchsorted(obs_loc, loc).clip(1, len(obs_loc) - 1)
    left = right - 1
    fraction = (loc - obs_loc[left]) / (obs_loc[right] - obs_loc[left])
    return event.g.new_tensor(
        (1 - fraction) * values[:, left] + fraction * values[:, right]
    )


def collect(name, method, event, detail, prediction):
    actual = detail["measured"][event.mask]
    prediction = prediction[event.mask]
    score = r2(actual, prediction, 0)
    rmse = (prediction - actual).square().mean(0).sqrt()
    nrmse = (rmse / actual.std(0, unbiased=False)) * 100
    output = []
    for k, floor in enumerate(detail["floors"]):
        role = "observed" if floor in detail["observed"] else "withheld"
        output.append(
            dict(
                event=name,
                method=method,
                floor=floor,
                role=role,
                R2=float(score[k]),
                RMSE=float(rmse[k]),
                NRMSE_percent=float(nrmse[k]),
                n=int(event.mask.sum()),
            )
        )
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoints", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory containing the UCLA nominal model and processed event arrays.",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--online", type=int, default=20)
    p.add_argument("--map-budget", type=int, default=0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    cfg = json.loads((args.checkpoints / "config.json").read_text(encoding="utf-8"))
    model = SpectralGraph().to(args.device)
    model.load_state_dict(
        torch.load(
            args.checkpoints / "graph_full.pt", map_location="cpu", weights_only=True
        )
    )
    model.eval().requires_grad_(False)
    ckpt = torch.load(
        args.checkpoints / "decoder.pt", map_location="cpu", weights_only=True
    )
    decoder = FourierDecoder(cfg["seed"]).to(args.device, dtype=torch.float64)
    decoder.load_state_dict(ckpt["model"])
    decoder.eval().requires_grad_(False)
    chart, events, raw = field_cases(args.data_dir, args.device)
    shared = Case("UCLA shared 3 events", chart, None, events)
    sources = Case("UCLA source two events", chart, None, events[:2])
    z0, h = infer(model, shared)
    source_z, source_h = infer(model, sources)
    operational = {
        "initial_shared_log_coordinates": npa(z0).tolist(),
        "source_only_log_coordinates": npa(source_z).tolist(),
    }
    if args.map_budget:
        cz, diag = refine(shared, z0, args.map_budget)
        operational["stage_C_shared"] = {"z": npa(cz).tolist(), **diag}
    else:
        cz = None
    m, k, c = chart.matrix(z0 if cz is None else cz)
    v = torch.linalg.eigvalsh(m.rsqrt()[:, None] * k * m.rsqrt()).sqrt()
    operational["frequencies_hz"] = npa(v / (2 * np.pi)).tolist()
    rows = []
    for event, detail in zip(events, raw, strict=True):
        channels = np.array(detail["floors"]) - 2

        def log(method, motion):
            rows.extend(collect(event.name, method, event, detail, motion))

        log("interpolation", interpolate(event, detail))
        log(
            "nominal_FOH",
            full_response(chart, z0.new_zeros((1, chart.dim)), event.g, DT)[
                0, :, 2, channels
            ],
        )
        log(
            "shared_initial_FOH",
            full_response(chart, z0[None], event.g, DT)[0, :, 2, channels],
        )
        if cz is not None:
            log(
                "shared_refined_FOH",
                full_response(chart, cz[None], event.g, DT)[0, :, 2, channels],
            )
        y, res, loss = adapt(shared, event, decoder, z0, h, ckpt["a_ref"], args.online)
        log("shared_conditioned", y[:, 2, channels])
        operational[event.name] = {
            "online_first": loss[0] if loss else None,
            "online_last": loss[-1] if loss else None,
            "midpoint_eq_MSE": float(
                (res[1::2] / ckpt["a_ref"]).square().sum(-1).mean()
            ),
        }
        if event is events[-1]:
            for name, steps in (
                ("frozen_transfer", 0),
                ("target_conditioned", args.online),
            ):
                y, res, loss = adapt(
                    sources, event, decoder, source_z, source_h, ckpt["a_ref"], steps
                )
                log(name, y[:, 2, channels])
        print("Scored measured", event.name, flush=True)
        write(args.out / "floor_metrics.json", rows)
        write(args.out / "operational.json", operational)
    with (args.out / "floor_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for key in sorted({(row["event"], row["method"], row["role"]) for row in rows}):
        subset = [x for x in rows if (x["event"], x["method"], x["role"]) == key]
        summary[" / ".join(key)] = {
            "median_R2": float(np.median([v["R2"] for v in subset])),
            "median_NRMSE_pct": float(np.median([v["NRMSE_percent"] for v in subset])),
            "floors": len(subset),
        }
    write(args.out / "summary.json", summary)
    print(
        json.dumps({k: v for k, v in summary.items() if k.endswith("withheld")}),
        flush=True,
    )


if __name__ == "__main__":
    main()
