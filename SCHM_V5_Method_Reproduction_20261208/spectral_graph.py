"""Sensitivity-guided spectral graph and original-record development cases."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from dynamics import Chart, full_response, sensitivity

FAMILIES = (
    "uniform",
    "gradient",
    "random",
    "biased_prior",
    "single_loss",
    "multiple_loss",
)
TRAIN_RECORDS = ("G00", "G03", "G05", "G06", "G08", "G12")
VALID_RECORDS = ("G01", "G02")
DT = 0.02
BANDS = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 25.00001)


@dataclass
class Event:
    g: torch.Tensor
    observed: torch.Tensor
    sensors: torch.Tensor
    sigma: torch.Tensor
    reference: torch.Tensor
    name: str
    mask: torch.Tensor | None = None


@dataclass
class Case:
    name: str
    chart: Chart
    truth: torch.Tensor
    events: list[Event]


def event_features(chart, event):
    """Eight band RMS energies, signed residual coupling and masked similarities."""
    with torch.no_grad():
        z = chart.mass.new_zeros(chart.dim)
        nominal, J = sensitivity(chart, z, event.g, DT, event.sensors)
        # The statistical weights used in the inverse loss are diagonal by event.
        J = J / event.sigma[None, :, None]
        residual = (event.observed - nominal) / event.sigma
        jfft = torch.fft.rfft(J, dim=0, norm="ortho")
        rfft = torch.fft.rfft(residual, dim=0, norm="ortho")
        f = torch.fft.rfftfreq(len(event.g), DT, device=z.device)
        frequency_weight = f.new_full(f.shape, 2.0)
        frequency_weight[0] = 1
        if len(event.g) % 2 == 0:
            frequency_weight[-1] = 1
        energies, innovations, relations = [], [], []
        for low, high in zip(BANDS[:-1], BANDS[1:], strict=True):
            select = (f >= low) & (f < high)
            X = jfft[select] * frequency_weight[select, None, None].sqrt()
            R = rfft[select] * frequency_weight[select, None].sqrt()
            X = X.flatten(0, 1)
            if X.shape[0] == 0:
                e = z.new_zeros(chart.dim)
                energies.append(e)
                innovations.append(e)
                relations.append(z.new_zeros(chart.dim, chart.dim))
                continue
            norm = torch.linalg.vector_norm(X, dim=0)
            signed = (X.mH @ R.flatten()).real
            normalized = X / (norm + 1e-12)
            energies.append(norm.square() / (J.shape[0] * J.shape[1]))
            innovations.append(signed / (norm * torch.linalg.vector_norm(R) + 1e-12))
            relations.append((normalized.mH @ normalized).real.abs())
        energy = torch.stack(energies, -1)
        valid = energy.sum(-1) > 1e-16
        cosine = torch.stack(relations, dim=-1).mean(-1)
        phys = chart.nominal_tokens()
        observed_floor = (chart.story[:, None] == event.sensors).any(-1).to(z)
        feat = torch.cat(
            (
                phys,
                observed_floor[:, None],
                torch.log1p(energy),
                torch.stack(innovations, -1),
            ),
            dim=-1,
        )
        return feat.float(), cosine.float(), valid


class GraphLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.self_layer = nn.Linear(width, width)
        self.mechanical = nn.Linear(width, width, bias=False)
        self.sensitivity = nn.Linear(width, width, bias=False)
        self.global_context = nn.Linear(width, width, bias=False)
        self.norm = nn.LayerNorm(width)

    def forward(self, h, mech, similarity, use_relations):
        pooled = h.mean(-2, keepdim=True)
        value = self.self_layer(h) + self.global_context(pooled)
        if use_relations:
            value = value + self.mechanical(mech @ h) + self.sensitivity(similarity @ h)
        return self.norm(h + nn.functional.gelu(value))


class SpectralGraph(nn.Module):
    def __init__(self, width=64, depth=3, bound=0.85):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(22, width), nn.GELU(), nn.Linear(width, width)
        )
        self.layers = nn.ModuleList(GraphLayer(width) for _ in range(depth))
        self.readout = nn.ModuleList(nn.Linear(width, 1) for _ in range(3))
        self.context = nn.Linear(width, width)
        self.bound = bound
        for layer in self.readout:
            nn.init.normal_(layer.weight, std=0.006)
            nn.init.zeros_(layer.bias)

    def forward(self, features, cosine, valid, mech, kinds, arm="full"):
        h = self.embed(features)
        weights = valid[..., None].to(h)
        n = weights.sum(1)
        nominal_only = torch.cat(
            (features[:, 0, :, :5], torch.zeros_like(features[:, 0, :, 5:])), dim=-1
        )
        h = torch.where(
            n > 0, (h * weights).sum(1) / n.clamp_min(1), self.embed(nominal_only)
        )
        common = valid[..., None] & valid[..., None, :]
        rel = (cosine * common).sum(1) / common.sum(1).clamp_min(1)
        pair = common.any(1) & ~torch.eye(
            rel.shape[-1], device=rel.device, dtype=torch.bool
        )
        unnormalized = torch.where(pair, (rel / 0.25).exp(), torch.zeros_like(rel))
        rel = unnormalized / unnormalized.sum(-1, keepdim=True).clamp_min(1e-10)
        if arm == "shuffled":
            p = torch.arange(rel.shape[-1], device=rel.device).roll(rel.shape[-1] // 3)
            rel = rel[:, p, :][:, :, p]
        for layer in self.layers:
            h = layer(h, mech, rel, arm not in ("relation_free",))
        logits = torch.stack([layer(h).squeeze(-1) for layer in self.readout], dim=-1)
        z = (
            self.bound
            * logits.gather(-1, kinds[None, :, None].expand(len(h), -1, -1))
            .squeeze(-1)
            .tanh()
        )
        return z, self.context(h.mean(-2))


def records(directory: Path):
    """Load the prescribed 0.02 s ground-acceleration records in m/s^2."""
    bank = {}
    for key in (*TRAIN_RECORDS, *VALID_RECORDS):
        path = directory / f"{key}.npy"
        if not path.is_file():
            raise FileNotFoundError(f"Required ground-motion record is missing: {path}")
        values = np.load(path, allow_pickle=False)
        if values.ndim == 2 and 1 in values.shape:
            values = values.ravel()
        if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
            raise ValueError(
                f"{path} must contain a finite one-dimensional acceleration record"
            )
        bank[key] = values
    return bank


def make_cases(split, per_family, seed, device, bank, steps, noise=0.05):
    seeds = {"train": 172, "validation": 383, "test": 637}
    rng = np.random.default_rng(np.random.SeedSequence([seed, seeds[split]]))

    def t(a):
        return torch.as_tensor(a, dtype=torch.float64, device=device)

    source = TRAIN_RECORDS if split == "train" else VALID_RECORDS
    cases = []
    for fid, family in enumerate(FAMILIES):
        for j in range(per_family):
            n = 10
            base = np.array((1000.0, 2e6, 1e4))[:, None] * np.ones((3, n))
            global_scale = np.exp(rng.normal(0, 0.12, (3, 1)))
            physical = base * global_scale
            if fid == 1:
                physical *= np.exp(
                    rng.uniform(-0.29, 0.29, (3, 1)) * np.linspace(-1, 1, n)
                )
            if fid in (2, 3, 4, 5):
                physical *= np.exp(rng.normal(0, 0.13, (3, n)))
            if fid in (4, 5):
                ids = rng.choice(n, 1 if fid == 4 else 3, replace=False)
                physical[1, ids] *= rng.uniform(0.65, 0.84, len(ids))
            physical[0] *= 10000 / physical[0].sum()
            perturb = rng.choice((-1, 1), (3, n)) * rng.uniform(0.20, 0.30, (3, n))
            if fid == 3:
                perturb[1] = rng.uniform(0.20, 0.30)
            nominal = physical * (1 + perturb)
            nominal[0] *= 10000 / nominal[0].sum()
            chart = Chart(*t(nominal))
            truth = chart.identify(t(physical))
            sensors = np.sort(rng.choice(n, 2 + (j + fid) % 4, replace=False))
            events = []
            chosen = (
                tuple(rng.choice(source, 2, replace=False))
                if split == "train"
                else source
            )
            for rec in chosen:
                values = bank[rec]
                count = min(len(values), steps)
                # Pick the most energetic contiguous window, with zero start for this benchmark.
                start = int(
                    np.argmax(np.convolve(values**2, np.ones(count), mode="valid"))
                )
                g = t(values[start : start + count])
                sz = torch.tensor(sensors, device=device)
                reference = full_response(chart, truth[None], g, DT)[0]
                a = reference[:, 2, sz]
                sig = (a.std(0, unbiased=False) * noise).clamp_min(1e-6)
                y = a + t(rng.standard_normal(a.shape)) * sig
                events.append(Event(g, y, sz, sig, reference, f"{rec}:{start}:{count}"))
            cases.append(Case(f"{split}:{family}:{j}", chart, truth, events))
    return cases


def stack_features(cases):
    return tuple(
        torch.stack(z)
        for z in zip(
            *(
                tuple(
                    torch.stack(u)
                    for u in zip(
                        *(event_features(case.chart, e) for e in case.events),
                        strict=True,
                    )
                )
                for case in cases
            ),
            strict=True,
        )
    )
