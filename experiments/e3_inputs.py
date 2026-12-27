from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from andi.runtime.artifacts import read_json
from andi.runtime.configuration import SOURCE, absolute_path, identifier
from andi.runtime.records import immutable_json
from experiments.e2_inputs import INFERENCE_FIELDS, author_split

MODALITIES = ('FLAIR', 'T1', 'T1ce', 'T2')
METHODS = ('baseline', 'mean_clip', 'median_clip', 'mean_softplus', 'median_softplus')
ACTIONS = {'sample': 'inference', 'fit': 'replay', 'maps': 'inference', 'score': 'replay'}


def ordered_roles(config):
    development = author_split(config.data.validation_split, 'scans_val.csv', 62)
    test = author_split(config.data.test_split, 'scans_test.csv', 251)
    if set(development).intersection(test):
        raise ValueError('Development and test cohorts overlap')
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
    released = OmegaConf.load(SOURCE / 'conf/data/brats21.yaml').checkpoint
    if config.run.checkpoint_role != 'released-ema' or experiment.checkpoint_id != 'released-ema-232':
        raise ValueError('E3 requires the released EMA')
    if config.evaluation.model != released or config.evaluation.dataset_path != config.data.path:
        raise ValueError('E3 evaluator must use the configured BraTS21 inputs and the released EMA')
    if config.trainer.backend != 'reference':
        raise ValueError('E3 requires the reference backend configuration')
    validate_science(config)


def validate_science(config):
    author = OmegaConf.load(SOURCE / 'conf/eval.yml')
    excluded = {'dataset_path', 'path_to_csv', 'model', 'output', 'output_mf'}
    changed = [key for key in author if key not in excluded and config.evaluation[key] != author[key]]
    if changed:
        raise ValueError(f'E3 requires unchanged author settings: {", ".join(changed)}')
    if list(config.experiment.kernels) != [0, 3, author.kernel_size]:
        raise ValueError('E3 requires the archived unfiltered, MF3 and MF5 settings')
    rules = config.experiment.reference
    if dict(rules) != dict(delta=1e-12, scale_floor=0.1, lesion_margin=3, sample_limit=2048, sample_seed=731003):
        raise ValueError('Changing the archived reference recipe requires separate review')
    names = tuple(Path(config.evaluation[key]).name for key in ('output', 'output_mf'))
    if names != ('ANDi.csv', 'ANDi_mf.csv'):
        raise ValueError('E3 preserves the original control CSV names')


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


def publish_manifest(artifact, provenance):
    immutable_json(artifact / 'manifest.json', provenance)


def array(saved, key, shape, dtype):
    values = saved[key]
    if values.shape != shape or values.dtype != np.dtype(dtype) or not np.isfinite(values).all():
        raise ValueError(f'Invalid {key} shape, dtype or values')
    return values
