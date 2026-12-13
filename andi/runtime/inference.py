import time

import torch

from andi.evaluation.postprocessing import gmean


def paired_seed(seed, row, step, axial_batch, split):
    if not 0 <= axial_batch < 32:
        raise ValueError("Paired protocol supports at most 32 axial batches")
    return ((1 << 40) if split == "test" else 0) + ((seed + row) * 1000 + step) * 32 + axial_batch


@torch.no_grad()
def anomaly_map(model, diffusion, image, protocol, seed, row, split, slice_batch):
    image = image * 2 - 1
    slices = image.permute(0, 4, 1, 2, 3).reshape(-1, 4, 128, 128)
    parts = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    for batch_index, batch in enumerate(slices.split(slice_batch)):
        if protocol == "author-evaluation":
            residuals = diffusion.normative_diffusion(model, batch, 75, 200, False, 0.8).cpu()
        else:
            residuals = torch.zeros(len(batch), 125, 4, 128, 128, device="cuda")
            for step in reversed(range(75, 200)):
                torch.cuda.manual_seed(paired_seed(seed, row, step, batch_index, split))
                t = (torch.ones(len(batch)) * step).long().cuda()
                noisy, noise = diffusion.noise_images(batch, t, pyramid=False)
                prediction = model(noisy, t)
                residuals[:, step - 75] = (diffusion.ddpm_mu_t(noisy, noise, t) - diffusion.ddpm_mu_t(noisy, prediction, t)) ** 2
            residuals = residuals.cpu()
        parts.append(gmean(residuals, dim=1))
    aggregation = torch.cat(parts).view(1, 155, 4, 128, 128).permute(0, 2, 3, 4, 1)
    result = aggregation.max(dim=1)[0][0].contiguous()
    torch.cuda.synchronize()
    if not torch.isfinite(result).all():
        raise RuntimeError("Nonfinite anomaly map")
    return result.numpy(), time.perf_counter() - start
