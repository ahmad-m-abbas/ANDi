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


def diverse(base, budget, correlation):
    cost = np.abs(correlation.copy())
    np.fill_diagonal(cost, np.inf)
    pair = np.unravel_index(cost.argmin(), cost.shape)
    selected = list(pair)
    while len(selected) < budget:
        selected.append(int(cost[selected].sum(axis=0).argmin()))
    return sorted(base[t] for t in selected)


def candidates(conf, alpha, correlation):
    base = list(range(conf['start'], conf['stop']))
    configs, groups = {'baseline': base}, {}
    for budget in conf['budgets']:
        family = {}
        for name, policy in [('t', uniform), ('noise', noise_fraction), ('log_snr', log_snr)]:
            family[f'k{budget}_{name}'] = policy(base, budget, alpha)
        family[f'k{budget}_diverse'] = diverse(base, budget, correlation)
        if conf['edge_subsets']:
            family[f'k{budget}_low'] = base[:budget]
            family[f'k{budget}_high'] = base[-budget:]
        for seed in conf['random_subset_seeds']:
            family[f'k{budget}_random{seed}'] = random_subset(base, budget, seed)
        configs.update(family)
        groups[f'k{budget}'] = list(family)
    return configs, groups
