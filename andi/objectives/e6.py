import math

import torch
from torch.nn import functional as F


def regularization_loss(model, diffusion, images, inputs, config, augmentation_rng, *, beta, gamma):
    """Noise MSE with configurable penalties on the sa4 decoder-entrance output."""
    if not all(math.isfinite(weight) and weight >= 0 for weight in (beta, gamma)):
        raise ValueError('Regularization beta and gamma must be finite and nonnegative')
    noisy, noise, timesteps = inputs
    if beta or gamma:
        features = []
        handle = model.sa4.register_forward_hook(lambda module, args, output: features.append(output))
        try:
            prediction = model(noisy, timesteps)
        finally:
            handle.remove()
        z, = features
        embedding = z.square().mean()
    else:
        prediction = model(noisy, timesteps)
        embedding = prediction.new_zeros(())
    sensitivity = prediction.new_zeros(())
    if gamma:
        energy = prediction.square().flatten(1).mean(1).sum()
        derivative, = torch.autograd.grad(energy, z, create_graph=True, retain_graph=True)
        sensitivity = derivative.square().mean()
    mse = F.mse_loss(prediction, noise)
    weighted_embedding, weighted_sensitivity = beta * embedding, gamma * sensitivity
    return mse + weighted_embedding + weighted_sensitivity, dict(
        ddpm=mse, embedding=embedding, sensitivity=sensitivity,
        weighted_embedding=weighted_embedding, weighted_sensitivity=weighted_sensitivity,
    )
