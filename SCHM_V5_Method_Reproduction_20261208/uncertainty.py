import numpy as np
from pathlib import Path


def mapping(x):
    mass = np.exp(np.pad(x[..., :9], [(0, 0)] * (x.ndim - 1) + [(0, 1)]))
    mass /= mass.sum(axis=-1, keepdims=True)
    return np.concatenate((mass, np.exp(x[..., 9:])), axis=-1)


def calc(seed, n=1500):
    rng = np.random.default_rng(seed)
    true = rng.normal(0, 0.18, (100, 29))
    truth = mapping(true)
    noise = rng.normal(size=true.shape)
    base = np.repeat([0.045, 0.052, 0.078], [9, 10, 10])
    result = []
    for mult in (1, 2):
        sig = mult * base
        shrink = 0.18**2 / (0.18**2 + sig**2)
        mean = shrink * (true + sig * noise)
        sd = np.sqrt(shrink) * sig
        estimated = mapping(mean)
        post = mapping(mean[:, None, :] + sd * rng.normal(size=(100, n, 29)))
        lo, hi = np.quantile(post, (0.025, 0.975), axis=1)
        for sl in (slice(0, 10), slice(10, 20), slice(20, 30)):
            result.append(
                [
                    100 * np.mean(np.abs((estimated / truth - 1)[:, sl])),
                    100 * np.mean(((hi - lo) / estimated)[:, sl]),
                    100 * np.mean(((lo <= truth) & (truth <= hi))[:, sl]),
                ]
            )
    return np.array(result)
