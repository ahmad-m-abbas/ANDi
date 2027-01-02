import numpy as np
import torch

from andi.data.brats import MODALITIES
from andi.diffusion.uncertainty import gaussian_input, noise_prediction



@torch.inference_mode()
def calibration_statistics(model, diffusion, config, dataset, steps, seed, *, max_slices, slice_batch, log_scale=None):
    if min(len(dataset), max_slices, slice_batch) < 1:
        raise ValueError("Calibration requires nonempty healthy slices and positive batch sizes")
    indices = np.linspace(0, len(dataset) - 1, min(max_slices, len(dataset)), dtype=int)
    device = diffusion.alpha.device
    generator = torch.Generator(device=device).manual_seed(seed)
    shape = (len(steps), len(MODALITIES))
    count = torch.zeros(len(MODALITIES), device=device, dtype=torch.int64)
    sums = torch.zeros(shape, device=device, dtype=torch.float64)
    coverage = torch.zeros((*shape, 2), device=device, dtype=torch.int64)
    calibrated = torch.zeros_like(coverage)
    axes = (0, 2, 3)
    for start in range(0, len(indices), slice_batch):
        slices = torch.stack([dataset[int(index)] for index in indices[start:start + slice_batch]])
        slices = slices.to(device)
        foreground = slices > 0
        count += foreground.sum(dim=axes)
        images = slices * 2 - 1
        for index, step in enumerate(steps):
            noisy, noise, t = gaussian_input(diffusion, images, step, generator)
            mean, log_variance = noise_prediction(model, noisy, t, config)
            ratio = (noise - mean).square() * (-log_variance).exp()
            sums[index] += ratio.masked_fill(~foreground, 0).sum(dim=axes, dtype=torch.float64)
            if log_scale is not None:
                scale = log_scale[index][None, :, None, None].exp()
                for sigma_index, threshold in enumerate((1, 4)):
                    coverage[index, :, sigma_index] += ((ratio <= threshold) & foreground).sum(dim=axes)
                    calibrated[index, :, sigma_index] += (
                        (ratio <= threshold * scale) & foreground
                    ).sum(dim=axes)
    if (count == 0).any() or not torch.isfinite(sums).all():
        raise ValueError("Calibration requires finite foreground residuals for every modality")
    return ((sums / count).cpu(), (coverage / count[:, None]).cpu(),
            (calibrated / count[:, None]).cpu(), len(indices))


def fit_log_variance_scale(model, diffusion, config, dataset, steps, seed, *, max_slices, slice_batch):
    if config["loss_type"] not in ("nll", "hybrid"):
        raise ValueError("Variance fitting requires an NLL or hybrid checkpoint")
    ratios, _, _, count = calibration_statistics(
        model, diffusion, config, dataset, steps, seed, max_slices=max_slices, slice_batch=slice_batch,
    )
    if (ratios <= 0).any():
        raise ValueError("A calibration cell has zero residual variance")
    return ratios.log().to(device=diffusion.alpha.device, dtype=torch.float32), count
