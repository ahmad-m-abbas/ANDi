import numpy as np


def spaced(start, end, budget, coordinate):
    available = list(range(start, end + 1))
    selected = []
    for target in np.linspace(coordinate[start], coordinate[end], budget):
        closest = min(available, key=lambda i: (abs(coordinate[i] - target), i))
        selected.append(closest)
        available.remove(closest)
    return sorted(selected)


def uniform(base, budget, alpha):
    return spaced(base[0], base[-1], budget, np.arange(len(alpha)))


def noise_fraction(base, budget, alpha):
    return spaced(base[0], base[-1], budget, 1 - alpha)


def log_snr(base, budget, alpha):
    return spaced(base[0], base[-1], budget, np.log(alpha / (1 - alpha)))


def random_subset(base, budget, seed):
    return sorted(np.random.default_rng(seed).choice(base, size=budget, replace=False).tolist())
