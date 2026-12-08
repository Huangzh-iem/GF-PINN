"""Offline learning and independent V5 online branches."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
import torch
from torch import nn

from dynamics import Chart, FourierDecoder, full_response, sensitivity
from spectral_graph import (
    DT,
    TRAIN_RECORDS,
    VALID_RECORDS,
    Case,
    Event,
    SpectralGraph,
    event_features,
    make_cases,
    records,
    stack_features,
)

HERE = Path(__file__).resolve().parent


def npa(t):
    return t.detach().cpu().numpy()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def mape(chart, z, truth):
    return [
        float(100 * (x / y - 1).abs().mean())
        for x, y in zip(chart.physical(z), chart.physical(truth), strict=True)
    ]


def r2(ref, pred, axis):
    variability = (ref - ref.mean(0)).square().sum(axis)
    if bool((variability <= 0).any()):
        raise ValueError("R-squared is undefined for a constant reference response.")
    return 1 - (pred - ref).square().sum(axis) / variability


def infer(net, case, arm="full", batch=None):
    if batch is None:
        batch = tuple(
            torch.stack(x)[None]
            for x in zip(
                *(event_features(case.chart, e) for e in case.events), strict=True
            )
        )
    with torch.no_grad():
        z, h = net(*batch, case.chart.mechanical().float(), case.chart.kinds, arm)
    return z[0].double(), h[0].double()


def learn_graph(train, valid, args):
    X, V = stack_features(train), stack_features(valid)
    y = torch.stack([c.truth for c in train]).float()
    vy = torch.stack([c.truth for c in valid]).float()
    chart = train[0].chart
    mech = chart.mechanical().float()
    result, logs = {}, []
    for arm in ("full", "relation_free", "shuffled"):
        torch.manual_seed(args.seed)
        net = SpectralGraph().to(args.device)
        opt = torch.optim.Adam(net.parameters(), lr=0.001)
        rng = torch.Generator().manual_seed(args.seed)
        best = float("inf")
        for epoch in range(args.graph_epochs):
            net.train()
            losses = []
            for ids in torch.randperm(len(train), generator=rng).split(16):
                z, _ = net(*(a[ids] for a in X), mech, chart.kinds, arm)
                loss = (
                    nn.functional.huber_loss(z, y[ids], delta=0.15)
                    + 0.0001 * z.square().mean()
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(float(loss.detach()))
            net.eval()
            with torch.no_grad():
                vz, _ = net(*V, mech, chart.kinds, arm)
                val = float(nn.functional.huber_loss(vz, vy, delta=0.15))
            logs.append(
                dict(
                    arm=arm,
                    epoch=epoch + 1,
                    train=float(np.mean(losses)),
                    validation=val,
                )
            )
            if val < best:
                best = val
                saved = {k: v.cpu().clone() for k, v in net.state_dict().items()}
        torch.save(saved, args.out / f"graph_{arm}.pt")
        net.load_state_dict(saved)
        net.requires_grad_(False)
        result[arm] = net
        print(f"GNN {arm}: validation Huber {best:.6f}", flush=True)
    with torch.no_grad():
        first_z, first_h = result["full"](*V, mech, chart.kinds)
        second_z, second_h = result["full"](*(x.flip(1) for x in V), mech, chart.kinds)
    torch.testing.assert_close(first_z, second_z, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(first_h, second_h, rtol=1e-6, atol=1e-7)
    return result, logs, X, V


def train_decoder(train, valid, net, X, V, args):
    torch.manual_seed(args.seed + 1)
    decoder = FourierDecoder(args.seed).to(args.device, dtype=torch.float64)
    opt = torch.optim.Adam(decoder.parameters(), lr=0.001)
    rng = np.random.default_rng(args.seed + 30)
    quota = min(args.train_per_family, max(1, args.decoder_cases // 6))
    selected = [
        i * args.train_per_family + j
        for i in range(6)
        for j in rng.choice(args.train_per_family, quota, replace=False)
    ]
    scale = (
        torch.stack(
            [e.reference.square().mean((0, 2)) for c in train for e in c.events]
        )
        .mean(0)
        .sqrt()
    )
    a_ref = float(
        torch.stack(
            [c.chart.mass.sum() * e.g.square().mean() for c in train for e in c.events]
        )
        .mean()
        .sqrt()
    )

    def rows(cases, features, indices):
        records = []
        for i in indices:
            case = cases[i]
            z, h = infer(net, case, batch=tuple(a[i : i + 1] for a in features))
            records.append((case, z, h, case.chart.nominal_modes()))
        return records

    training = rows(train, X, selected)
    validate = rows(valid, V, range(len(valid)))

    def loss(record, event):
        case, z, h, mode = record
        eta = z.new_zeros((1, case.chart.n, 4))
        motion, res, _, _ = decoder(
            case.chart, z[None], event.g, DT, h[None], eta, mode
        )
        delta = (motion[0, ::2] - event.reference) / scale[None, :, None]
        return (
            delta.square().mean((0, 2)).sum()
            + (res[0, ::2] / a_ref).square().sum(-1).mean()
        )

    best = float("inf")
    logs = []
    for epoch in range(args.decoder_epochs):
        online = []
        decoder.train()
        for picks in np.array_split(
            rng.permutation(len(training)), max(1, len(training) // 3)
        ):
            opt.zero_grad()
            for i in picks:
                rec = training[i]
                for event in rec[0].events:
                    step = loss(rec, event)
                    (step / (len(picks) * len(rec[0].events))).backward()
                    online.append(float(step.detach()))
            nn.utils.clip_grad_norm_(decoder.parameters(), 3.0)
            opt.step()
        decoder.eval()
        with torch.no_grad():
            val = np.mean(
                [float(loss(row, e)) for row in validate for e in row[0].events]
            )
        logs.append(
            dict(epoch=epoch + 1, train=float(np.mean(online)), validation=float(val))
        )
        if val < best:
            best = val
            saved = {k: v.cpu().clone() for k, v in decoder.state_dict().items()}
        print(f"Decoder {epoch+1}: validation {val:.6f}", flush=True)
    torch.save(
        {"model": saved, "response_scales": npa(scale).tolist(), "a_ref": a_ref},
        args.out / "decoder.pt",
    )
    decoder.load_state_dict(saved)
    decoder.requires_grad_(False)
    return decoder, a_ref, logs


def adapt(case, event, decoder, start, embedding, a_ref, steps):
    z = nn.Parameter(start.detach().clone())
    eta = nn.Parameter(z.new_zeros(case.chart.n, 4))
    opt = torch.optim.Adam((z, eta), lr=0.001)
    active = event.mask if event.mask is not None else slice(None)
    basis = case.chart.nominal_modes()
    losses = []
    for _ in range(steps):
        motion, res, _, _ = decoder(
            case.chart,
            z[None],
            event.g,
            DT,
            embedding[None],
            eta[None],
            basis,
            initial_coordinates=start[None],
        )
        obs = (
            (
                (motion[0, ::2, 2, event.sensors][active] - event.observed[active])
                / event.sigma
            )
            .square()
            .mean()
        )
        eq = (res[0, ::2] / a_ref).square().sum(-1).mean()
        loss = obs + eq + 0.01 * (z - start).square().sum() + 0.01 * eta.square().sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            z.clamp_(-0.85, 0.85)
        losses.append(float(loss.detach()))
    with torch.no_grad():
        motion, res, correction, Phi = decoder(
            case.chart,
            z[None],
            event.g,
            DT,
            embedding[None],
            eta[None],
            basis,
            initial_coordinates=start[None],
        )
        m = case.chart.matrix(z)[0]
        torch.testing.assert_close(
            Phi[0].mT @ (m[:, None] * Phi[0]),
            torch.eye(case.chart.n, device=z.device, dtype=z.dtype),
            atol=2e-10,
            rtol=2e-10,
        )
        assert float(correction.abs().max()) <= 0.25
    return motion[0, ::2], res[0], losses


def refine(case, start, max_nfev, smooth=0.0, freq_target=None):
    calls = 0

    def residual(x):
        nonlocal calls
        calls += 1
        z = start.new_tensor(x)
        blocks = []
        with torch.no_grad():
            for e in case.events:
                mask = e.mask if e.mask is not None else slice(None)
                prediction = full_response(case.chart, z[None], e.g, DT)[
                    0, :, 2, e.sensors
                ]
                blocks.append(
                    ((prediction[mask] - e.observed[mask]) / e.sigma).flatten()
                )
            if freq_target is not None:
                m, k, _ = case.chart.matrix(z)
                w = torch.linalg.eigvalsh(m.rsqrt()[:, None] * k * m.rsqrt()).sqrt()
                expected = z.new_tensor(freq_target)
                blocks.append((w[: len(expected)] - expected) / (0.015 * expected))
            if smooth:
                _, k, c = case.chart.physical(z)
                blocks.append(np.sqrt(smooth) * torch.diff(k.log()))
                if case.chart.nc == case.chart.n:
                    blocks.append(np.sqrt(smooth) * torch.diff(c.log()))
        return npa(torch.cat((*blocks, z)))

    ret = least_squares(
        residual,
        npa(start).clip(-0.85, 0.85),
        bounds=(-0.85, 0.85),
        method="trf",
        jac="2-point",
        max_nfev=max_nfev,
        ftol=1e-8,
        xtol=1e-8,
        gtol=1e-8,
    )
    return start.new_tensor(ret.x), dict(
        nfev=ret.nfev,
        all_calls=calls,
        physical_replays=calls * len(case.events),
        cost=float(ret.cost),
        status=ret.status,
    )


def information(case, z):
    blocks = []
    for e in case.events:
        j = sensitivity(case.chart, z, e.g, DT, e.sensors)[1] / e.sigma[None, :, None]
        blocks.append(npa(j).reshape(-1, case.chart.dim))
    j = np.concatenate(blocks)
    nt, n = case.chart.nm, case.chart.n
    a, b = np.arange(nt, nt + n), np.r_[0:nt, nt + n : case.chart.dim]
    rem = j[:, a] - j[:, b] @ np.linalg.lstsq(j[:, b], j[:, a], rcond=1e-12)[0]
    spectrum = np.linalg.svd(j, compute_uv=False)
    return {
        "singular_values": spectrum.tolist(),
        "k_information_retention": float(
            np.linalg.norm(rem) ** 2 / np.linalg.norm(j[:, a]) ** 2
        ),
        "local_log_sd": np.sqrt(
            np.diag(np.linalg.inv(j.T @ j + np.eye(j.shape[1])))
        ).tolist(),
        "point": "physical refinement endpoint",
    }


def acceptance(device, g):
    from scipy.signal import lsim

    t = lambda q: torch.as_tensor(q, device=device, dtype=torch.float64)
    g = t(g[:384])
    chart = Chart(t([1000.0] * 10), t([2e6] * 10), t([1e4] * 10))
    z = t(np.linspace(-0.16, 0.15, 29))
    m, k, c = chart.physical(z)
    truth = full_response(chart, z[None], g, DT)
    # Independent FOH reference, with the state output in physical units.
    matrix_mass, matrix_k, matrix_c = map(npa, chart.matrix(z))
    size = chart.n
    normalized_k = matrix_k / matrix_mass[:, None]
    normalized_c = matrix_c / matrix_mass[:, None]
    transition = np.block(
        [[np.zeros((size, size)), np.eye(size)], [-normalized_k, -normalized_c]]
    )
    drive = np.r_[np.zeros(size), -np.ones(size)][:, None]
    _, states, _ = lsim(
        (transition, drive, np.eye(2 * size), np.zeros((2 * size, 1))),
        U=npa(g),
        T=np.arange(len(g)) * DT,
        interp=True,
    )
    displacement, velocity = np.split(states, 2, axis=1)
    acceleration = -displacement @ normalized_k.T - velocity @ normalized_c.T
    reference = t(np.stack((displacement, velocity, acceleration), axis=1))[None]
    torch.testing.assert_close(truth, reference, atol=2e-10, rtol=1e-9)
    d = FourierDecoder(131).to(device, dtype=torch.float64)
    for p in d.parameters():
        nn.init.zeros_(p)
    h = t(np.zeros((1, 64)))
    eta = t(np.zeros((1, 10, 4)))
    zero = t(np.zeros((1, 29)))
    basis = chart.nominal_modes()
    solution, res, _, _ = d(chart, zero, g, DT, h, eta, basis)
    exact = full_response(chart, zero, g, DT)
    torch.testing.assert_close(solution[:, ::2], exact, atol=2e-10, rtol=1e-9)
    assert float(res.detach().abs().max()) < 1e-9
    modified = g.clone()
    modified[193:] += 2.0
    changed = d(chart, zero, modified, DT, h, eta, basis)[0]
    torch.testing.assert_close(
        solution[:, :385], changed[:, :385], atol=1e-10, rtol=1e-9
    )
    scaled = Chart(chart.mass * 7, chart.stiffness * 7, chart.damping * 7)
    torch.testing.assert_close(
        full_response(scaled, z[None], g, DT), truth, atol=2e-10, rtol=1e-9
    )
    return {
        "foh_reference_max_error": float((truth - reference).abs().max()),
        "zero_correction_diagonal_max_error": float(
            (solution[:, ::2] - exact).detach().abs().max()
        ),
        "causal_prefix_max_error": float(
            (solution[:, :385] - changed[:, :385]).detach().abs().max()
        ),
        "common_scale_invariance": True,
        "event_order_invariance": "checked by train entry",
    }


def evaluate(test, graphs, decoder, a_ref, args):
    rows, budgets = [], []
    for index, case in enumerate(test):
        zero = case.truth.new_zeros(case.chart.dim)
        xs = tuple(
            torch.stack(x)[None]
            for x in zip(
                *(event_features(case.chart, e) for e in case.events), strict=True
            )
        )
        estimates = {arm: infer(net, case, arm, xs) for arm, net in graphs.items()}
        zA, h = estimates["full"]
        models = {"prior": zero, **{key: val[0] for key, val in estimates.items()}}
        if index < args.map_cases:
            for cap in args.budgets:
                for label, start in (("nominal", zero), ("learned", zA)):
                    z, diag = refine(case, start, cap)
                    budgets.append(
                        dict(
                            case=case.name,
                            start=label,
                            budget=cap,
                            mape=mape(case.chart, z, case.truth),
                            **diag,
                        )
                    )
                    if index == 0 and label == "learned" and cap == args.budgets[-1]:
                        write(args.out / "local_information.json", information(case, z))
            for label, weight in (("direct_MAP", 0.0), ("direct_MAP_smooth", 0.1)):
                z, diag = refine(case, zero, args.budgets[-1], weight)
                models[label] = z
                budgets.append(
                    dict(
                        case=case.name,
                        start=label,
                        budget=args.budgets[-1],
                        mape=mape(case.chart, z, case.truth),
                        **diag,
                    )
                )
        for event in case.events:
            held = np.setdiff1d(np.arange(case.chart.n), npa(event.sensors))
            for arm, z in models.items():
                replay = full_response(case.chart, z[None], event.g, DT)[0]
                score = r2(event.reference[:, :, held], replay[:, :, held], (0, 2))
                rows.append(
                    dict(
                        case=case.name,
                        event=event.name,
                        arm=arm,
                        stage="A/D",
                        mape=mape(case.chart, z, case.truth),
                        R2=npa(score).tolist(),
                    )
                )
            for arm, steps in (("frozen", 0), ("conditioned", args.online)):
                motion, res, loss = adapt(case, event, decoder, zA, h, a_ref, steps)
                score = r2(event.reference[:, :, held], motion[:, :, held], (0, 2))
                rows.append(
                    dict(
                        case=case.name,
                        event=event.name,
                        arm=arm,
                        stage="B",
                        R2=npa(score).tolist(),
                        loss=loss,
                        eq_native=float((res[::2] / a_ref).square().sum(-1).mean()),
                        eq_midpoint=float((res[1::2] / a_ref).square().sum(-1).mean()),
                    )
                )
        print("Scored", case.name, flush=True)
        write(args.out / "events.json", rows)
        write(args.out / "budgets.json", budgets)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=131)
    p.add_argument("--data-seed", type=int, default=131)
    p.add_argument("--train-per-family", type=int, default=8)
    p.add_argument("--validation-per-family", type=int, default=2)
    p.add_argument("--test-per-family", type=int, default=1)
    p.add_argument("--train-steps", type=int, default=384)
    p.add_argument("--test-steps", type=int, default=2688)
    p.add_argument("--graph-epochs", type=int, default=65)
    p.add_argument("--decoder-epochs", type=int, default=7)
    p.add_argument("--decoder-cases", type=int, default=18)
    p.add_argument("--online", type=int, default=20)
    p.add_argument("--map-cases", type=int, default=2)
    p.add_argument("--budgets", type=int, nargs="+", default=(4, 10, 20))
    p.add_argument(
        "--ground-dir",
        type=Path,
        required=True,
        help="Directory containing the 0.02 s G00-G12 ground-motion inputs.",
    )
    p.add_argument("--out", type=Path, default=HERE.parent / "outputs" / "v5")
    args = p.parse_args()
    bank = records(args.ground_dir)
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    write(args.out / "verification.json", acceptance(args.device, bank["G12"]))
    write(
        args.out / "config.json",
        dict(
            vars(args),
            out=str(args.out),
            ground_dir=str(args.ground_dir),
            a_ref_definition="training RMS norm of the projected prescribed base force",
            training_records=TRAIN_RECORDS,
            development_records=VALID_RECORDS,
            ground_sha256={
                k: hashlib.sha256(
                    (args.ground_dir / f"{k}.npy").read_bytes()
                ).hexdigest()
                for k in bank
            },
        ),
    )
    train = make_cases(
        "train",
        args.train_per_family,
        args.data_seed,
        args.device,
        bank,
        args.train_steps,
    )
    valid = make_cases(
        "validation",
        args.validation_per_family,
        args.data_seed,
        args.device,
        bank,
        args.train_steps,
    )
    test = make_cases(
        "test", args.test_per_family, args.data_seed, args.device, bank, args.test_steps
    )
    with (args.out / "cases.csv").open("w", newline="", encoding="utf-8") as store:
        writer = csv.writer(store)
        writer.writerow(("case", "record_start_length", "observed_floors"))
        writer.writerows(
            (c.name, e.name, " ".join(str(s + 1) for s in npa(e.sensors)))
            for c in (*train, *valid, *test)
            for e in c.events
        )
    graphs, glog, X, V = learn_graph(train, valid, args)
    decoder, a_ref, dlog = train_decoder(train, valid, graphs["full"], X, V, args)
    write(args.out / "training.json", {"graph": glog, "decoder": dlog})
    rows = evaluate(test, graphs, decoder, a_ref, args)
    result = {}
    for arm in sorted({r["arm"] for r in rows}):
        items = [r for r in rows if r["arm"] == arm]
        result[arm] = {
            "structures": len({q["case"] for q in items}),
            "cases": len(items),
            "mean_R2_UVA": np.mean([x["R2"] for x in items], axis=0).tolist(),
        }
        k = result[arm]
        if "mape" in items[0]:
            k["mean_MAPE_MKC"] = np.mean([x["mape"] for x in items], axis=0).tolist()
        else:
            k["eq_midpoint"] = float(np.mean([x["eq_midpoint"] for x in items]))
    write(args.out / "summary.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
