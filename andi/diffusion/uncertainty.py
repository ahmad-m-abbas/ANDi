import torch

from andi.evaluation.score_types import E5_SCORE_TYPES

EPSILON = 1e-8
SCORE_TYPES = E5_SCORE_TYPES


def noise_prediction(model, noisy, timesteps, config):
    prediction = model(noisy, timesteps).float()
    if prediction.shape != (noisy.shape[0], 2 * noisy.shape[1], *noisy.shape[2:]):
        raise ValueError("Expected paired noise mean and log variance channels")
    mean, raw_log_variance = prediction.chunk(2, dim=1)
    return mean, raw_log_variance.clamp(config["log_variance_min"], config["log_variance_max"])


def gaussian_input(diffusion, images, step, generator):
    noise = torch.randn(images.shape, dtype=images.dtype, device=images.device, generator=generator)
    t = torch.full((len(images),), step, dtype=torch.long, device=images.device)
    alpha_bar = diffusion.alpha_hat[step]
    return alpha_bar.sqrt() * images + (1 - alpha_bar).sqrt() * noise, noise, t


def score_channels(images, steps, config, score_types, log_scale, variance_map):
    scores = set(score_types)
    if not steps or not scores or len(scores) != len(score_types) or scores.difference(SCORE_TYPES):
        raise ValueError("Expected a nonempty timestep sequence and unique E5 scores")
    if log_scale is not None and (log_scale.shape != (len(steps), images.shape[1]) or
                                  not torch.isfinite(log_scale).all()):
        raise ValueError("Log variance scales must match timesteps and modalities")
    uncertainty = variance_map or bool(scores - {"original"})
    if uncertainty or log_scale is not None:
        if config is None:
            raise ValueError("Uncertainty scoring requires an E5 mean-and-variance model")
        if config["loss_type"] == "mse":
            raise ValueError("The matched MSE head supports only the original score")
    channels = (*score_types, "variance") if variance_map else tuple(score_types)
    return channels, uncertainty


def log_transition_error(diffusion, noisy, noise, mean, timesteps):
    mu_true = diffusion.ddpm_mu_t(noisy, noise, timesteps)
    mu_predicted = diffusion.ddpm_mu_t(noisy, mean, timesteps)
    return (mu_true - mu_predicted).square().log()


def accumulate_uncertainty(totals, noise, mean, log_variance, log_scale):
    if log_scale is not None:
        log_variance = log_variance + log_scale[None, :, None, None]
    variance = log_variance.exp()
    if "variance" in totals:
        totals["variance"] += variance
    if "standardized" not in totals and "nll" not in totals:
        return
    standardized = (noise - mean).square() / (variance + EPSILON)
    if "standardized" in totals:
        totals["standardized"] += (standardized + EPSILON).log()
    if "nll" in totals:
        totals["nll"] += 0.5 * (standardized + log_variance)


@torch.inference_mode()
def score_slices(model, diffusion, images, steps, generator, config, score_types, *,
                 log_scale=None, variance_map=False, paired_log_scale=None):
    steps = tuple(steps)
    channels, uncertainty = score_channels(images, steps, config, score_types, log_scale, variance_map)
    totals = {name: torch.zeros_like(images) for name in channels}
    paired_totals = {}
    if paired_log_scale is not None:
        if log_scale is not None or not {"standardized", "nll"}.issubset(totals):
            raise ValueError("Paired calibration requires raw standardized and NLL scores")
        score_channels(images, steps, config, ("standardized", "nll"), paired_log_scale, False)
        paired_totals = {name: torch.zeros_like(images) for name in ("standardized", "nll")}
    for index, step in enumerate(steps):
        noisy, noise, t = gaussian_input(diffusion, images, step, generator)
        if config is None:
            mean, log_variance = model(noisy, t), None
        else:
            mean, log_variance = noise_prediction(model, noisy, t, config)
        if "original" in totals:
            totals["original"] += log_transition_error(diffusion, noisy, noise, mean, t)
        if uncertainty:
            scale = log_scale[index] if log_scale is not None else None
            accumulate_uncertainty(totals, noise, mean, log_variance, scale)
        if paired_totals:
            accumulate_uncertainty(paired_totals, noise, mean, log_variance, paired_log_scale[index])
    for accumulator in (totals, paired_totals):
        for name, total in accumulator.items():
            total.div_(len(steps))
            if name in ("original", "standardized"):
                total.exp_()
    return totals | {f"calibrated-{name}": total for name, total in paired_totals.items()}
