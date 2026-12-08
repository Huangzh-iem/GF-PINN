"""V5 physical coordinates, exact FOH, and a causal diagonal modal decoder."""

import torch
from torch import nn


def foh_state_kernels(transition, forcing, samples):
    """Return T**k B for the left and right FOH input weights."""
    kernels = forcing.transpose(-1, -2).unsqueeze(-3)
    power = transition.transpose(-1, -2)
    while kernels.shape[-3] < samples - 1:
        kernels = torch.cat((kernels, kernels @ power.unsqueeze(-3)), dim=-3)
        power = power @ power
    return kernels[..., : samples - 1, :, :]


class Chart:
    """Log ratios about a positive nominal model, with fixed total mass if free."""

    def __init__(self, mass, stiffness, damping, mode="total"):
        if mode not in ("scale_normalized", "total", "fixed", "rayleigh"):
            raise ValueError(f"Unknown mass/damping coordinate chart: {mode}")
        self.mass, self.stiffness, self.damping = mass, stiffness, damping
        self.n, self.mode = len(mass), mode
        self.nm = self.n - 1 if mode in ("total", "scale_normalized") else 0
        self.nc = 2 if mode == "rayleigh" else self.n
        self.dim = self.nm + self.n + self.nc
        self.kinds = torch.tensor(
            [0] * self.nm + [1] * self.n + [2] * self.nc, device=mass.device
        )
        self.story = torch.cat(
            (
                torch.arange(self.nm, device=mass.device),
                torch.arange(self.n, device=mass.device),
                (
                    torch.arange(self.nc, device=mass.device)
                    if self.nc == self.n
                    else torch.full((2,), -1, device=mass.device)
                ),
            )
        )

    def physical(self, z):
        zm, zk, zc = z.split((self.nm, self.n, self.nc), dim=-1)
        if self.nm:
            eta = torch.cat((zm, torch.zeros_like(zm[..., :1])), dim=-1)
            m = self.mass.sum() * torch.softmax(self.mass.log() + eta, dim=-1)
        else:
            m = self.mass.expand(*z.shape[:-1], self.n)
        return m, self.stiffness * zk.exp(), self.damping * zc.exp()

    def matrix(self, z):
        m, k, c = self.physical(z)
        eye = torch.eye(self.n, device=z.device, dtype=z.dtype)
        d = eye - eye.roll(1, dims=0).tril(-1)
        km = d.mT @ (k[..., None] * d)
        if self.mode == "rayleigh":
            cm = (
                c[..., 0, None, None] * torch.diag_embed(m) + c[..., 1, None, None] * km
            )
        else:
            cm = d.mT @ (c[..., None] * d)
        return m, km, cm

    def identify(self, properties):
        m, k, c = properties
        mass = (m / self.mass).log()
        return (
            torch.cat(
                (
                    mass[:-1] - mass[-1],
                    (k / self.stiffness).log(),
                    (c / self.damping).log(),
                )
            )
            if self.nm
            else torch.cat(((k / self.stiffness).log(), (c / self.damping).log()))
        )

    def nominal_tokens(self):
        to = self.mass
        pos = (self.story.to(to) + 1) / self.n
        nominal = torch.cat(
            (self.mass[:-1] if self.nm else to[:0], self.stiffness, self.damping)
        )
        # Use dimensionless within-family nominal ratios.
        denom = torch.cat(
            (
                self.mass.mean().expand(self.nm),
                self.stiffness.mean().expand(self.n),
                self.damping if self.nc == 2 else self.damping.mean().expand(self.nc),
            )
        )
        return torch.cat(
            (
                nn.functional.one_hot(self.kinds, 3).to(to),
                pos[:, None],
                (nominal / denom).log()[:, None],
            ),
            dim=-1,
        )

    def mechanical(self):
        s = self.story
        a = ((s[:, None] - s).abs() <= 1) & (s[:, None] >= 0) & (s >= 0)
        a.fill_diagonal_(False)
        return a.to(self.mass) / a.sum(-1, keepdim=True).clamp_min(1)

    def nominal_modes(self):
        zero = self.mass.new_zeros(self.dim)
        m, k, _ = self.matrix(zero)
        inv = m.rsqrt()
        eig, q = torch.linalg.eigh(inv[:, None] * k * inv)
        return inv[:, None] * q, eig.sqrt()


def full_response(chart, z, g, dt):
    """Propagate the coupled state under a first-order-hold base input."""
    T = g.shape[-1]
    assert T >= 2
    m, k, c = chart.matrix(z)
    km = k / m[..., None]
    cm = c / m[..., None]
    n = chart.n
    eye = torch.eye(n, device=z.device, dtype=z.dtype).expand_as(km)
    A = torch.cat(
        (torch.cat((torch.zeros_like(eye), eye), -1), torch.cat((-km, -cm), -1)), -2
    )
    # A balanced displacement/velocity state keeps matrix_exp well conditioned.
    bal = z.new_tensor([20.0] * n + [1.0] * n + [1.0, 1.0])
    aug = nn.functional.pad(A, (0, 2, 0, 2))
    aug[..., n : 2 * n, 2 * n] = -1.0
    aug[..., 2 * n, 2 * n + 1] = 1.0
    ratio = bal[:, None] / bal
    ex = torch.linalg.matrix_exp(dt * aug * ratio) / ratio
    right = ex[..., : 2 * n, -1] / dt
    left = ex[..., : 2 * n, -2] - right
    rows = foh_state_kernels(
        ex[..., : 2 * n, : 2 * n], torch.stack((left, right), -1), T
    )
    force = torch.stack((g[..., :-1], g[..., 1:]), -1)
    fft = 1 << (2 * T - 4).bit_length()
    conv = (
        torch.fft.rfft(rows.transpose(-1, -2), n=fft, dim=-3)
        * torch.fft.rfft(force, n=fft, dim=-2)[..., None, :]
    ).sum(-1)
    response = torch.fft.irfft(conv, n=fft, dim=-2)[..., : T - 1, :]
    uv = nn.functional.pad(response, (0, 0, 1, 0))
    u, v = uv.split(n, dim=-1)
    absolute = -(u @ km.mT + v @ cm.mT)
    return torch.stack((u, v, absolute), dim=-2)


def sensitivity(chart, z, g, dt, sensors, step=2e-4):
    eye = torch.eye(chart.dim, device=z.device, dtype=z.dtype)
    offsets = torch.cat((torch.zeros_like(eye[:1]), step * eye, -step * eye))
    results = []
    with torch.no_grad():
        for points in (z + offsets).split(12):
            results.append(full_response(chart, points, g, dt)[..., 2, sensors])
    base, plus, minus = torch.cat(results, dim=0).split((1, chart.dim, chart.dim))
    return base[0], (plus - minus).movedim(0, -1) / (2 * step)


def symmetric_invsqrt(G):
    # Newton–Schulz preserves the symmetric map and is differentiable at G=I.
    eye = torch.eye(G.shape[-1], dtype=G.dtype, device=G.device)
    scale = G.diagonal(dim1=-2, dim2=-1).mean(dim=-1)[..., None, None]
    Y = G / scale
    W = eye.expand_as(G)
    for _ in range(12):
        T = 0.5 * (3 * eye - W @ Y)
        Y, W = Y @ T, T @ W
    return 0.5 * (W + W.mT) * scale.rsqrt()


def diag_foh(force, dt, omega2, beta):
    wd2 = omega2 - beta.square()
    if not bool((wd2 > 0).all()):
        raise ValueError("V5's diagonal decoder requires positive underdamped modes")
    wd = wd2.sqrt()
    pole = torch.complex(-beta, wd)
    x = pole * dt
    f1 = torch.expm1(x) / x
    f2 = (torch.expm1(x) - x) / x.square()
    inc = dt * (force[..., :-1, :] * f1 + torch.diff(force, dim=-2) * f2)
    n = inc.shape[-2]
    t = torch.arange(n, device=force.device, dtype=force.dtype) * dt
    exp = torch.exp(t[:, None] * pole[..., None, :])
    fft = 1 << (2 * n - 1).bit_length()
    sol = torch.fft.ifft(
        torch.fft.fft(exp, n=fft, dim=-2) * torch.fft.fft(inc, n=fft, dim=-2), dim=-2
    )[..., :n, :]
    sol = nn.functional.pad(sol, (0, 0, 1, 0))
    q = sol.imag / wd
    v = (sol * pole[..., None, :]).imag / wd
    a = force - 2 * beta[..., None, :] * v - omega2[..., None, :] * q
    return q, v, a


def project_modes(chart, coordinates, reference_modes):
    """Project the current operators into the reference modal subspace."""
    mass, stiffness, damping = chart.matrix(coordinates)
    gram = reference_modes.mT @ (mass[..., None] * reference_modes)
    basis = reference_modes @ symmetric_invsqrt(gram)
    projected_k = basis.mT @ stiffness @ basis
    projected_c = basis.mT @ damping @ basis
    participation = (basis.mT @ mass[..., None]).squeeze(-1)
    return basis, projected_k, projected_c, participation, mass


class FourierDecoder(nn.Module):
    def __init__(self, seed, width=64):
        super().__init__()
        rng = torch.Generator().manual_seed(seed)
        self.register_buffer("gaussian", torch.randn((3, 16), generator=rng))
        # Shared modewise head supports 10 and 15 modes with the same learned weights.
        self.context = nn.Linear(width + 9, width)
        self.fourier = nn.Linear(96, width, bias=False)
        self.net = nn.Sequential(
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, 1),
        )
        nn.init.normal_(self.net[-1].weight, std=0.003)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        chart,
        z,
        g,
        dt,
        embedding,
        eta,
        nominal_modes,
        *,
        initial_coordinates=None,
    ):
        Phi0, nominal_omega = nominal_modes
        Phi, kp, cp, part, mass = project_modes(chart, z, Phi0)
        omega2 = kp.diagonal(dim1=-2, dim2=-1)
        beta = cp.diagonal(dim1=-2, dim2=-1) / 2
        g = (g if g.ndim > 1 else g[None, :]).expand(len(z), -1)
        tg = torch.stack((g[..., :-1], (g[..., :-1] + g[..., 1:]) * 0.5), dim=-1)
        g2 = torch.cat((tg.flatten(-2), g[..., -1:]), dim=-1)
        t = torch.arange(g2.shape[-1], device=z.device, dtype=z.dtype) * dt / 2
        freq = (nominal_omega[:3, None] * self.gaussian.to(z)).flatten()
        ft = t[:, None] * freq
        time_features = self.fourier(torch.cat((ft.sin(), ft.cos()), dim=-1))
        # During online adaptation the neural conditioning remains fixed at z0.
        coordinates = z if initial_coordinates is None else initial_coordinates
        summaries = []
        for kind in range(3):
            sub = coordinates[:, chart.kinds == kind]
            if sub.shape[-1]:
                # Smoothed coordinate norm keeps derivatives finite at zero.
                summaries.extend((sub.mean(-1), (sub.square().mean(-1) + 1e-12).sqrt()))
            else:
                summaries.extend(
                    (
                        torch.zeros_like(coordinates[:, 0]),
                        torch.zeros_like(coordinates[:, 0]),
                    )
                )
        shared = torch.cat((embedding, torch.stack(summaries, dim=-1)), dim=-1)
        if initial_coordinates is None:
            context_omega2, context_beta, context_part, context_mass = (
                omega2,
                beta,
                part,
                mass,
            )
        else:
            _, k0, c0, context_part, context_mass = project_modes(
                chart, coordinates, Phi0
            )
            context_omega2 = k0.diagonal(dim1=-2, dim2=-1)
            context_beta = c0.diagonal(dim1=-2, dim2=-1) / 2
        omega = context_omega2.sqrt()
        physics = torch.stack(
            (
                omega.log(),
                context_beta / omega,
                context_part.abs() / context_mass.sum(-1, keepdim=True).sqrt(),
            ),
            dim=-1,
        )
        ctx = self.context(
            torch.cat(
                (shared[:, None, :].expand(-1, Phi.shape[-1], -1), physics), dim=-1
            )
        )
        base = self.net(time_features[None, :, None, :] + ctx[:, None, :, :]).squeeze(
            -1
        )
        # Four per-mode online coefficients, in fixed physical-time functions.
        w = nominal_omega[0]
        design = torch.stack(
            (torch.ones_like(t), t / (t[-1] + dt), (w * t).sin(), (w * t).cos()), dim=-1
        )
        correction = 0.25 * torch.tanh(base + design @ eta.mT)
        force = -g2[..., None] * part[:, None, :] * (1 + correction)
        q, v, a = diag_foh(force, dt / 2, omega2, beta)
        # Full projected residual always uses prescribed excitation without correction.
        residual = a + v @ cp.mT + q @ kp.mT + g2[..., None] * part[:, None, :]
        motion = torch.stack(
            (q @ Phi.mT, v @ Phi.mT, a @ Phi.mT + g2[..., None]), dim=-2
        )
        return motion, residual, correction, Phi
