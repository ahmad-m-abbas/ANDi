import getpass
import math
from pathlib import Path
from shutil import disk_usage
from tempfile import TemporaryDirectory
from time import perf_counter

from omegaconf import OmegaConf

from andi.evaluation.author import validate_author_kernels
from andi.runtime.artifacts import read_json
from andi.runtime.configuration import identifier, validate, validate_author_settings
from andi.runtime.entrypoint import experiment_main, freeze_subject_roles
from andi.runtime.records import (
    complete_evaluation, evaluation_execution, immutable_json, prepare_experiment_attempt, record_event,
    validated_attempt,
)
from experiments.e5_fresh_inputs import DRAW_PROTOCOL, healthy_dataset, require_fresh_config, roles


def run(config, overrides, allocation):
    require_fresh_config(config, 'inference')
    exp = config.experiment
    identifier(exp.training_run)
    if config.run.draw_protocol != DRAW_PROTOCOL or exp.slice_batch != 16:
        raise ValueError('Use the fresh paired E5 slice and noise protocol')
    freeze_subject_roles(config, roles(config, 'inference'))
    config = validate(config, check_inputs=False, inference_protocol=(DRAW_PROTOCOL, exp.slice_batch))
    validate_author_settings(config.evaluation, overrides={'size_splits': exp.slice_batch})
    validate_author_kernels(exp.kernels)
    attempt = prepare_experiment_attempt(config, overrides, allocation, module='experiments.e5_final_eval')
    with validated_attempt(config, attempt) as outcome:
        checkpoint = verify_checkpoint(config, read_json(attempt.parents[1] / 'source.json'))
        scratch = Path('/local/nvme')
        if not scratch.is_mount() or disk_usage(scratch).free < 24 * 1024**3:
            raise ValueError('E5 evaluation needs 24 GiB of node-local NVMe space')
        user_scratch = scratch / getpass.getuser()
        user_scratch.mkdir(exist_ok=True)
        with evaluation_execution(attempt, config) as evaluation:
            immutable_json(evaluation / 'checkpoint.json', checkpoint)
            with TemporaryDirectory(prefix='andi-e5-eval-', dir=user_scratch) as temporary:
                outcome['metrics'] = evaluate(config, attempt, evaluation, Path(temporary))
            outcome['evaluation'] = str(evaluation)


def verify_checkpoint(config, source):
    exp = config.experiment
    checkpoint = Path(config.evaluation.model).resolve()
    root = (Path(config.run.output_root) / 'e5' / exp.training_run).resolve()
    canonical = root / 'selected-ema.pt'
    if checkpoint != canonical or Path(exp.checkpoint.path).resolve() != canonical or not checkpoint.is_file():
        raise ValueError('Evaluation requires the selected checkpoint from its fresh training run')
    origin = read_json(root / 'source.json')
    training = read_json(root / 'run.json')
    result = read_json(root / 'completed.json')
    trained = training['configuration']
    frozen_roles = roles(config, 'training')
    diffusion_keys = ('noise_steps', 'beta_start', 'beta_end', 'size', 'channels')
    if (origin != source or training['identity']['run_id'] != exp.training_run or
            training['identity']['subjects'] != frozen_roles or
            trained['experiment']['arm'] != exp.arm or trained['experiment']['action'] != 'training' or
            any(trained['training'][key] != config.evaluation[key] for key in diffusion_keys) or
            trained['model'] != OmegaConf.to_container(config.model, resolve=True) or
            trained['objective'] != OmegaConf.to_container(config.objective, resolve=True)):
        raise ValueError('Checkpoint source, arm, model or training cohort differs')
    if (Path(result['checkpoint']).resolve() != checkpoint or not result['finished'] or
            result['step'] != result['target'] or not 0 < result['selected_step'] <= result['target'] or
            not math.isfinite(result['validation_mse'])):
        raise ValueError('Training and healthy selection must be complete before evaluation')
    return result | {'checkpoint_id': exp.checkpoint.id, 'source_revision': source['revision'],
                     'training_run': exp.training_run}


def calibrate(config, attempt, evaluation, scratch, model, diffusion, score_config, steps):
    import torch

    from andi.data.brats import MODALITIES
    from andi.evaluation.variance import calibration_statistics, fit_log_variance_scale

    exp = config.experiment
    fit = healthy_dataset(config, 'calibration_fit', scratch / 'fit', attempt)
    check = healthy_dataset(config, 'calibration_check', scratch / 'check', attempt)
    options = dict(max_slices=exp.calibration_slices, slice_batch=exp.slice_batch)
    scale, fitted = fit_log_variance_scale(model, diffusion, score_config, fit, steps,
                                          exp.calibration_seed, **options)
    _, raw_coverage, calibrated_coverage, checked = calibration_statistics(
        model, diffusion, score_config, check, steps, exp.calibration_seed + 1, log_scale=scale, **options,
    )
    if not all(torch.isfinite(item).all() for item in (scale, raw_coverage, calibrated_coverage)):
        raise ValueError('Calibration produced nonfinite statistics')
    immutable_json(evaluation / 'calibration.json', {
        'calibration_id': f'{config.run.run_id}/{config.run.evaluation_id}',
        'checkpoint_id': exp.checkpoint.id, 'timesteps': steps, 'modalities': list(MODALITIES),
        'fit_subjects': list(config.run.subjects.calibration_fit),
        'check_subjects': list(config.run.subjects.calibration_check),
        'fit_slices': fitted, 'check_slices': checked, 'seed': exp.calibration_seed,
        'log_variance_scale': scale.cpu().tolist(), 'raw_coverage': raw_coverage.tolist(),
        'calibrated_coverage': calibrated_coverage.tolist(),
    })
    return scale


def evaluate(config, attempt, evaluation, scratch):
    import numpy as np
    import torch
    from hydra.utils import instantiate

    from andi.data.brats import VOLUME_SHAPE
    from andi.data.loading import MRI_Volume
    from andi.diffusion.process import Diffusion
    from andi.diffusion.uncertainty import score_slices
    from andi.evaluation.controls import score_patient_cohort
    from andi.evaluation.evaluate import image_batches
    from andi.evaluation.patients import patient_writer
    from andi.evaluation.score_types import E5_SCORE_TYPES
    from andi.runtime.allocation import single_cuda_environment

    immutable_json(attempt / 'cuda.json', single_cuda_environment(include_capability=True))
    conf = OmegaConf.to_container(config.evaluation, resolve=True)
    exp = config.experiment
    subjects = list(config.run.subjects.test)
    model = instantiate(config.model).eval()
    model.load_state_dict(torch.load(conf['model'], weights_only=True, map_location='cpu'), strict=True)
    diffusion = Diffusion(conf['noise_steps'], conf['size'], conf['beta_start'], conf['beta_end'], 'cuda')
    steps = list(range(conf['start'], conf['stop']))
    score_config = {key: config.objective[key] for key in ('loss_type', 'log_variance_min', 'log_variance_max')}
    names = ('original',) if exp.arm == 'mse' else E5_SCORE_TYPES
    scale = None if exp.arm == 'mse' else calibrate(
        config, attempt, evaluation, scratch, model, diffusion, score_config, steps,
    )
    methods = names if scale is None else (*names, 'calibrated-standardized', 'calibrated-nll')
    shape = (len(subjects), *VOLUME_SHAPE)
    maps = {name: np.lib.format.open_memmap(scratch / f'{name}.npy', mode='w+', dtype=np.float32, shape=shape)
            for name in methods}
    labels = np.lib.format.open_memmap(scratch / 'labels.npy', mode='w+', dtype=bool, shape=shape)
    times = []
    for row, (image, label) in enumerate(MRI_Volume(conf)):
        started = perf_counter()
        if row >= len(subjects):
            raise ValueError('Unexpected extra subject in the evaluation loader')
        offset = 0
        generator = torch.Generator(device='cuda').manual_seed(conf['seed'] + row)
        for batch in image_batches(image, conf):
            batch = batch.to('cuda')
            values = score_slices(model, diffusion, batch, steps, generator, score_config, names,
                                  paired_log_scale=scale)
            for name, tensor in values.items():
                scores = tensor.amax(dim=1).permute(1, 2, 0).cpu().numpy()
                if not np.isfinite(scores).all():
                    raise ValueError(f'Nonfinite {name} score for {subjects[row]}')
                maps[name][row, ..., offset:offset + len(batch)] = scores
            offset += len(batch)
        if label[0].shape != VOLUME_SHAPE or offset != VOLUME_SHAPE[-1]:
            raise ValueError('Evaluation volume shape differs from the original dataset')
        labels[row] = label[0].numpy()
        times.append(perf_counter() - started)
        if (row + 1) % 25 == 0:
            record_event(attempt, 'running', progress={'subjects': row + 1})
    if len(times) != len(subjects):
        raise ValueError('Incomplete author cohort')
    patients = evaluation / 'patients.csv'
    metrics = {}
    with patient_writer(patients, subjects) as writer:
        for name in methods:
            outputs = conf.copy()
            if name != 'original':
                directory = evaluation / 'original-csv-outputs' / name
                directory.mkdir()
                for key in ('output', 'output_mf'):
                    outputs[key] = str(directory / Path(conf[key]).name)
            rows = score_patient_cohort(
                outputs, torch.from_numpy(maps[name]), torch.from_numpy(labels), exp.kernels, writer,
                subjects, times, config.run.evaluation_id, exp.checkpoint.id,
                score_method=f'{name}/cohort-normalized',
            )
            metrics.update({f'{name}/mf{kernel}/{key}': value
                            for kernel, summary in rows.items() for key, value in summary.items()})
    complete_evaluation(evaluation, metrics, patients, {role: len(ids) for role, ids in config.run.subjects.items()})
    return metrics


main = experiment_main('e5_final_eval', run)
if __name__ == '__main__':
    main()
