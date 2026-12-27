from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from andi.runtime.artifacts import read_json
from andi.runtime.configuration import SOURCE, absolute_path, identifier, validate_author_evaluation
from experiments.e2_inputs import INFERENCE_FIELDS, author_development_test

MODALITIES = ('FLAIR', 'T1', 'T1ce', 'T2')
METHODS = ('baseline', 'mean_clip', 'median_clip', 'mean_softplus', 'median_softplus')
ACTIONS = {'sample': 'inference', 'fit': 'replay', 'maps': 'inference', 'score': 'replay'}


def ordered_roles(config):
    development, test = author_development_test(config)
    if config.experiment.preflight:
        return {'reference': development[:2], 'validation': development[16:18]}
    return {'reference': development[:16], 'validation': development[16:24], 'test': test}


def validate_stage(config):
    experiment = config.experiment
    if config.run.experiment != 'e3' or ACTIONS.get(experiment.stage) != experiment.action:
        raise ValueError('E3 requires a matching sample, fit, maps or score action')
    allowed = ('validation', 'test') if experiment.stage in ('maps', 'score') else ('validation',)
    if experiment.cohort not in allowed or (experiment.preflight and experiment.cohort == 'test'):
        raise ValueError('Invalid E3 cohort for this stage')
    if config.evaluation.path_to_csv != config.data[f'{experiment.cohort}_split']:
        raise ValueError('E3 requires the author split for the configured cohort')
    if experiment.checkpoint_id != 'released-ema-232' or config.evaluation.dataset_path != config.data.path:
        raise ValueError('E3 requires the released checkpoint ID and configured BraTS21 inputs')
    author = validate_author_evaluation(config)
    if list(experiment.kernels) != [0, 3, author.kernel_size]:
        raise ValueError('E3 requires the archived unfiltered, MF3 and MF5 settings')
    recipe = OmegaConf.load(SOURCE / 'conf/experiment/e3.yaml').reference
    if experiment.reference != recipe:
        raise ValueError('Changing the archived reference recipe requires separate review')


def identity(config):
    conf = config.evaluation
    return dict(inference={key: conf[key] for key in INFERENCE_FIELDS}, dataset=conf.dataset_path,
                checkpoint_id=config.experiment.checkpoint_id, draw_protocol=config.run.draw_protocol,
                preflight=config.experiment.preflight, recipe=dict(config.experiment.reference),
                timesteps=list(range(conf.start, conf.stop)), modalities=list(MODALITIES),
                reference_subjects=list(config.run.subjects.reference))


def stage_root(config, value):
    if not value:
        raise ValueError('Missing upstream E3 run')
    path = absolute_path(value, output=True)
    identifier(path.name)
    if path.parent != Path(config.run.output_root).resolve() / 'e3' or path == Path(config.paths.run):
        raise ValueError('E3 inputs must belong to a distinct E3 run under the configured output root')
    return path


def manifest(config, root, subjects, **extra):
    return dict(identity=identity(config), run_id=root.name, stage=config.experiment.stage,
                cohort=config.experiment.cohort, subjects=list(subjects),
                source_revision=read_json(root / 'source.json')['revision'], **extra)


def upstream(config, root, stage, subjects):
    artifact = root / 'artifacts'
    provenance = read_json(artifact / 'manifest.json')
    source = read_json(root / 'source.json')
    expected = dict(identity=identity(config), run_id=root.name, stage=stage, subjects=list(subjects),
                    source_revision=source['revision'])
    if source['dirty'] or any(provenance.get(key) != value for key, value in expected.items()):
        raise ValueError(f'Incompatible {stage} artifact identity: {root}')
    if stage == 'maps' and provenance['cohort'] != config.experiment.cohort:
        raise ValueError('Map artifact cohort differs from requested scoring cohort')
    if read_json(artifact / 'complete.json') != {'subjects': list(subjects)}:
        raise ValueError(f'Incomplete {stage} artifact: {root}')
    files = {path.stem for path in artifact.glob('*.npz')}
    if files != set(subjects):
        raise ValueError(f'Missing or unexpected {stage} artifact subjects: {root}')
    return artifact, provenance


def array(saved, key, shape, dtype):
    values = saved[key]
    if values.shape != shape or values.dtype != np.dtype(dtype) or not np.isfinite(values).all():
        raise ValueError(f'Invalid {key} shape, dtype or values')
    return values
