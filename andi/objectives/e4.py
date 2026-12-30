import torch
from torch.nn import functional as F

from andi.objectives.ddpm import noise_mse


def validate_appearance(variant, augmentation_magnitude, consistency_lambda):
    if variant == 'baseline' and augmentation_magnitude == consistency_lambda == 0:
        return
    if variant in ('augmentation', 'consistency') and 0 < augmentation_magnitude < 1:
        if (variant == 'augmentation' and consistency_lambda == 0 or
                variant == 'consistency' and 0 < consistency_lambda < float('inf')):
            return
    raise ValueError('Invalid baseline, augmentation-only or consistency objective settings')


def appearance_loss(model, diffusion, images, inputs, config, augmentation_rng, *,
                    variant, augmentation_magnitude, consistency_lambda):
    validate_appearance(variant, augmentation_magnitude, consistency_lambda)
    if variant == 'baseline':
        loss, components = noise_mse(model, diffusion, images, inputs, config, augmentation_rng)
        return loss, components | {'consistency': loss.new_zeros(())}

    noisy, noise, timesteps = inputs
    prediction = model(noisy, timesteps)
    gamma = 1 + augmentation_magnitude * (2 * torch.rand((*images.shape[:2], 1, 1), generator=augmentation_rng) - 1)
    positive = images.clamp_min(torch.finfo(images.dtype).tiny)
    augmented = torch.where(images > 0, positive.pow(gamma.to(images.device)), images) * 2 - 1
    alpha = diffusion.alpha_hat[timesteps][:, None, None, None]
    paired_prediction = model(alpha.sqrt() * augmented + (1 - alpha).sqrt() * noise, timesteps)
    paired = 0.5 * (F.mse_loss(prediction, noise) + F.mse_loss(paired_prediction, noise))
    consistency = F.mse_loss(prediction, paired_prediction)
    return paired + consistency_lambda * consistency, {'ddpm': paired, 'consistency': consistency}
