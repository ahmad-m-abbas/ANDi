from pathlib import Path

from andi.evaluation.archive import valid_checkpoint_digest
from andi.evaluation.author import author_development_test
from andi.runtime.artifacts import read_json
from andi.runtime.entrypoint import experiment_main
from experiments.schedule_transfer import RELEASE, SCHEDULES, digest, run_inference
from experiments.threshold_transfer import read_replay_result

CONTROLS = {
    'e4': {'augmentation-only': 'baseline', 'consistency': 'augmentation-only'},
    'e5': {'nll': 'mse', 'hybrid': 'mse'},
    'e6': {'feature': 'baseline', 'sensitivity': 'baseline', 'combined': 'baseline'},
}


def eligible(config, identity):
    development, _ = author_development_test(config)
    paths = [Path(p) for p in config.experiment.validation_results]
    if len(paths) != 3:
        raise ValueError('Provide candidate, matched control and released dense validation evaluations')
    proofs = []
    labels = backend = None
    for path in paths:
        result = read_replay_result(path)
        producer = result['producer']
        score = result['original']['dice']
        if (result['preflight'] or producer['split'] != 'val' or producer['subjects'] != development
                or result['schedule'] != 'baseline' or producer['schedules'] != {'baseline': SCHEDULES['baseline']}
                or producer['draw_protocol'] != config.run.draw_protocol or producer['seed'] != config.run.seed
                or config.data.path != producer['config']['dataset_path'] or not 0 <= score <= 1):
            raise ValueError('Require full matched dense validation MF5 Yen Dice')
        if proofs and (labels != result['labels_sha256'] or backend != producer['backend']):
            raise ValueError('Validation label order or inference backend differs')
        labels, backend = result['labels_sha256'], producer['backend']
        proofs.append(dict(**producer['checkpoint'], evaluation=str(path), validation_dice=score,
                           result_sha256=digest(path / 'results.json')))
    candidate, control, released = proofs
    if (candidate['stage'] != control['stage'] or candidate['role'] != control['role']
            or CONTROLS[candidate['stage']].get(candidate['arm']) != control['arm']
            or len({p['sha256'] for p in proofs}) != 3 or released['sha256'] != RELEASE
            or candidate['validation_dice'] <= max(control['validation_dice'], released['validation_dice'])
            or not any(all(p.get(k) == v for k, v in identity.items()) for p in [candidate, control])):
        raise ValueError('Test requires a qualifying candidate or its exact matched control')
    return proofs


def checkpoint_identity(config):
    record = read_json(Path(config.experiment.ema_record))
    identity = {k: record[k] for k in ('stage', 'arm', 'role', 'id', 'sha256')}
    controls = CONTROLS[identity['stage']]
    if (identity['arm'] not in set(controls).union(controls.values())
            or identity['role'] not in ('selected-ema', 'endpoint-ema') or not identity['id']
            or identity['role'] != config.run.checkpoint_role or not valid_checkpoint_digest(identity['sha256'])
            or digest(Path(config.evaluation.model)) != identity['sha256'] or identity['sha256'] == RELEASE):
        raise ValueError('Use the pinned stage, arm and EMA role')
    return identity, eligible(config, identity) if config.experiment.split == 'test' else []


def load_ema(config, conf, identity, attempt):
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



def run(config, overrides, allocation):
    if config.run.experiment != 'checkpoint_transfer':
        raise ValueError('Select checkpoint transfer')
    run_inference(config, overrides, allocation, checkpoint_identity=checkpoint_identity, load_model=load_ema)


main = experiment_main('checkpoint_transfer', run)


if __name__ == '__main__':
    main()
