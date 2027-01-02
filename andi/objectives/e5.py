import math

import torch

from andi.diffusion.uncertainty import noise_prediction

LOSS_TYPES = ("mse", "nll", "hybrid")


def validate_uncertainty(loss_type, hybrid_mse_weight, log_variance_min, log_variance_max):
    if loss_type not in LOSS_TYPES:
        raise ValueError("Select the MSE, NLL or hybrid E5 objective")
    if not math.isfinite(hybrid_mse_weight) or hybrid_mse_weight < 0:
        raise ValueError("Hybrid MSE weight must be nonnegative and finite")
    if not all(map(math.isfinite, (log_variance_min, log_variance_max))) or log_variance_min >= log_variance_max:
        raise ValueError("Log variance bounds must be finite and ordered")


def uncertainty_loss(model, inputs, *, loss_type, hybrid_mse_weight, log_variance_min, log_variance_max):
    validate_uncertainty(loss_type, hybrid_mse_weight, log_variance_min, log_variance_max)
    config = dict(log_variance_min=log_variance_min, log_variance_max=log_variance_max)
    noisy, noise, timesteps = inputs
    mean, log_variance = noise_prediction(model, noisy, timesteps, config)
    residual = noise - mean
    squared_error = residual.square()
    if loss_type == "mse":
        loss = squared_error.mean()
    else:
        loss = 0.5 * (squared_error * torch.exp(-log_variance) + log_variance).mean()
        if loss_type == "hybrid":
            loss = loss + hybrid_mse_weight * squared_error.mean()
    metrics = gaussian_noise_metrics(residual.detach(), log_variance.detach(), config)
    return loss, metrics


def gaussian_noise_metrics(residual, log_variance, config):
    squared_error = residual.square()
    standardized = squared_error * torch.exp(-log_variance)
    return {
        "mse": squared_error.mean(),
        "nll": 0.5 * (standardized + log_variance).mean(),
        "mean_residual": residual.mean(),
        "mean_log_variance": log_variance.mean(),
        "mean_standardized_squared_residual": standardized.mean(),
        "coverage_1sigma": (standardized <= 1).float().mean(),
        "coverage_2sigma": (standardized <= 4).float().mean(),
        "fraction_at_lower_bound": (log_variance == config["log_variance_min"]).float().mean(),
        "fraction_at_upper_bound": (log_variance == config["log_variance_max"]).float().mean(),
    }
