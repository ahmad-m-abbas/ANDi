import numpy as np
from omegaconf import OmegaConf
from scipy.ndimage import binary_dilation, generate_binary_structure

from andi.runtime.artifacts import read_json
from andi.runtime.records import immutable_json, record_event
from experiments.e3_inputs import MODALITIES, array, identity, stage_root, upstream


def sample_coordinates(config, brain, lesion, row):
    conf, recipe = config.evaluation, config.experiment.reference
    structure = generate_binary_structure(conf.rank, conf.connectivity)
    eligible = brain & ~binary_dilation(lesion, structure=structure, iterations=recipe.lesion_margin)
    voxels = np.flatnonzero(eligible)
    if not voxels.size:
        raise ValueError('No nonlesion foreground voxels outside the lesion margin')
    rng = np.random.default_rng(recipe.sample_seed + row)
    selected = rng.choice(voxels, min(voxels.size, recipe.sample_limit), replace=False)
    return np.column_stack(np.unravel_index(selected, brain.shape))


def log_residuals(values, delta):
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError('Invalid squared residuals')
    return np.logaddexp(np.log(values, where=values > 0, out=np.full_like(values, -np.inf)),
                        np.float32(np.log(delta)))


def sample_residuals(config, deviations, coordinates):
    x, y, z = coordinates.T
    samples = log_residuals(deviations[z, :, :, x, y], config.experiment.reference.delta)
    if not np.isfinite(samples).all():
        raise ValueError('Nonfinite reference samples')
    return samples


def sample_file(config, path, coordinates):
    steps = np.arange(config.evaluation.start, config.evaluation.stop)
    with np.load(path, allow_pickle=False) as saved:
        found = array(saved, 'coordinates', coordinates.shape, coordinates.dtype)
        if not np.array_equal(found, coordinates):
            raise ValueError(f'Sampled coordinates differ from the ordered eligible voxels: {path}')
        if not np.array_equal(saved['timesteps'], steps) or tuple(saved['modalities']) != MODALITIES:
            raise ValueError(f'Sampled timestep or modality order differs: {path}')
        values = array(saved, 'samples', (len(coordinates), len(steps), len(MODALITIES)), np.float32)
        if np.any(values < np.float32(np.log(config.experiment.reference.delta))):
            raise ValueError(f'Sampled residuals below the configured log floor: {path}')
        return values


def fit_statistics(sample, scale_floor):
    mean = sample.mean(axis=0, dtype=np.float64)
    std = sample.std(axis=0, dtype=np.float64)
    median = np.median(sample, axis=0)
    mad = np.float32(1.4826) * np.median(np.abs(sample - median), axis=0)
    return {
        'mean': dict(center=mean.tolist(), scale=np.maximum(std, scale_floor).tolist(), std=std.tolist()),
        'median': dict(center=median.tolist(), scale=np.maximum(mad, scale_floor).tolist(), scaled_mad=mad.tolist()),
    }


def foreground(volume, label):
    return volume.gt(0).any(dim=0).numpy(), label.numpy()


def fit(config, attempt):
    from andi.data.loading import MRI_Volume

    root = attempt.parents[1]
    parent = stage_root(config, config.experiment.inputs.parent_run)
    subjects = list(config.run.subjects.reference)
    artifact, provenance = upstream(config, parent, 'sample', subjects)
    dataset = MRI_Volume(OmegaConf.to_container(config.evaluation, resolve=True)).dataset
    if dataset.df['BraTS21ID'].tolist()[:len(subjects)] != subjects:
        raise ValueError('Dataset order differs from frozen reference subjects')
    samples = []
    for row, subject in enumerate(subjects):
        brain, lesion = foreground(*dataset[row])
        coordinates = sample_coordinates(config, brain, lesion, row)
        samples.append(sample_file(config, artifact / f'{subject}.npz', coordinates))
        record_event(attempt, 'running', progress={'verified_reference_subjects': len(samples)})
    combined = np.concatenate(samples, axis=0)
    path = root / 'reference.json'
    stats = fit_statistics(combined, config.experiment.reference.scale_floor)
    record = dict(identity=identity(config), fit_run_id=root.name, sample_run=str(parent),
                  fit_source_revision=read_json(root / 'source.json')['revision'],
                  sample_provenance=provenance, samples_per_timestep_modality=len(combined),
                  counts_by_subject=dict(zip(subjects, map(len, samples))), **stats)
    immutable_json(path, record)
    return dict(reference=str(path), metrics={'reference_subjects': len(subjects),
                                              'samples_per_timestep_modality': len(combined)})


def read_fit(config, root):
    record = read_json(root / 'reference.json')
    source = read_json(root / 'source.json')
    if source['dirty'] or record['fit_source_revision'] != source['revision']:
        raise ValueError('Reference fit source identity differs')
    if record['fit_run_id'] != root.name:
        raise ValueError('Reference fit run identity differs')
    return record, validate_fit(config, record)


def validate_fit(config, record):
    expected = identity(config)
    provenance = record['sample_provenance']
    if record['identity'] != expected or provenance['identity'] != expected:
        raise ValueError('Reference fit differs from the requested E3 protocol')
    subjects = expected['reference_subjects']
    if provenance['stage'] != 'sample' or provenance['subjects'] != subjects:
        raise ValueError('Reference fit sample cohort differs')
    if provenance['run_id'] != stage_root(config, record['sample_run']).name:
        raise ValueError('Reference fit sample run identity differs')
    counts = record['counts_by_subject']
    if counts.keys() != set(subjects) or not all(0 < n <= expected['recipe']['sample_limit'] for n in counts.values()):
        raise ValueError('Reference fit lacks complete subject sample counts')
    if sum(counts.values()) != record['samples_per_timestep_modality']:
        raise ValueError('Reference fit sample count differs')
    return parameters(record, expected)


def parameters(record, expected):
    shape = (len(expected['timesteps']), len(expected['modalities']))
    floor = np.float32(expected['recipe']['scale_floor'])
    result = {}
    for family, spread in (('mean', 'std'), ('median', 'scaled_mad')):
        center, scale, raw = (np.asarray(record[family][key], dtype=np.float32)
                              for key in ('center', 'scale', spread))
        finite = all(values.shape == shape and np.isfinite(values).all() for values in (center, scale, raw))
        if not finite or np.any(raw < 0) or not np.array_equal(scale, np.maximum(raw, floor)):
            raise ValueError(f'Reference fit lacks valid {family} timestep/modality coverage')
        result[family] = center, scale
    return result
