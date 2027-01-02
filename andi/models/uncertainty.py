import torch

from andi.models.unet import UNet


def build_uncertainty_unet(c_in, c_out, img_size, device, initial_weights=None):
    if c_in != 4 or c_out != 8:
        raise ValueError("E5 requires four inputs and eight outputs")
    channels = c_in
    model = UNet(c_in=c_in, c_out=c_out, img_size=img_size, device=device)
    with torch.no_grad():
        model.outc.weight[channels:].zero_()
        model.outc.bias[channels:].zero_()
    if initial_weights is not None:
        weights = dict(initial_weights)
        for key in ("outc.weight", "outc.bias"):
            target = model.state_dict()[key]
            if weights[key].shape != target[:channels].shape:
                raise ValueError("Initialization requires a four-output ANDi EMA state dict")
            weights[key] = torch.cat((weights[key], torch.zeros_like(target[channels:])))
        model.load_state_dict(weights, strict=True)
    return model.to(device)
