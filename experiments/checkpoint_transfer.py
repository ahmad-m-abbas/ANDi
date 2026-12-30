from pathlib import Path

from andi.runtime.artifacts import read_json
from experiments.schedule_transfer import RELEASE, ROOT, digest


def validation_record(path):
    import csv

    record = read_json(path)
    producer = record['producer']
    with (ROOT / 'splits/BraTS21/scans_val.csv').open() as stream:
        development = [row['BraTS21ID'] for row in csv.DictReader(stream)]
    if (producer.get('split') != 'val' or producer['subjects'] != development
            or record['schedule'] != 'baseline' or producer['seed'] != 73
            or producer['draw_protocol'] != 'author-global-155-slices'):
        raise ValueError('Checkpoint selection requires matched dense validation replay')
    score = record['original']['dice']
    if not 0 <= score <= 1:
        raise ValueError('Invalid validation Dice')
    return producer, score


def eligible(args, identity):
    candidate, control, released = map(validation_record, args.validation_results)
    chosen, score = candidate
    reference, reference_score = control
    original, original_score = released
    matched = reference['checkpoint']
    if (chosen['checkpoint']['sha256'] == matched['sha256']
            or matched['stage'] != chosen['checkpoint']['stage']
            or matched['role'] != chosen['checkpoint']['role']
            or original['checkpoint']['sha256'] != RELEASE
            or matched['arm'] not in {'baseline', 'augmentation-only', 'mse'}
            or any(p['config']['dataset_path'] != str(args.data.resolve())
                   for p in (chosen, reference, original))
            or score <= max(reference_score, original_score)):
        raise ValueError('Candidate must improve dense validation MF5 Yen Dice over both references')
    if identity not in (chosen['checkpoint'], matched):
        raise ValueError('Use the eligible candidate or its matched control')
    return [dict(path=str(p.resolve()), sha256=digest(p)) for p in args.validation_results]


def load_ema(conf, identity):
    import torch
    from andi.diffusion.process import Diffusion
    from andi.models.unet import UNet

    device = torch.device('cuda', 0)
    torch.manual_seed(conf['seed'])
    saved = torch.load(conf['model'], weights_only=True, map_location='cpu')
    weights = saved.get('ema_model', saved)
    channels = weights['outc.weight'].shape[0]
    if channels != (8 if identity['stage'] == 'e5' else 4):
        raise ValueError('EMA output channels differ from the declared stage')
    model = UNet(c_out=channels, img_size=conf['size'], device=device)
    model.load_state_dict(weights, strict=True)
    if channels == 8:
        head = model.outc
        mean = torch.nn.Conv2d(head.in_channels, 4, head.kernel_size)
        mean.load_state_dict({key: value[:4] for key, value in head.state_dict().items()})
        model.outc = mean
    diffusion = Diffusion(conf['noise_steps'], conf['size'], conf['beta_start'], conf['beta_end'], device)
    return model.to(device).eval(), diffusion
