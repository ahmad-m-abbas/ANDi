from torch.nn import functional as F


def diffusion_inputs(diffusion, images, config):
    timesteps = diffusion.sample_timesteps(len(images)).to(images.device)
    noisy, noise = diffusion.noise_images(
        images * 2 - 1, timesteps, pyramid=config['pyramid'],
        simplex=config['simplex'], discount=config['discount'])
    return noisy, noise, timesteps


def noise_mse(model, diffusion, images, inputs, config, augmentation_rng):
    noisy, noise, timesteps = inputs
    loss = F.mse_loss(model(noisy, timesteps), noise)
    return loss, {'ddpm': loss}
