import hashlib
from pathlib import Path

from omegaconf import OmegaConf

from andi.runtime.configuration import validate, validate_author_settings
from andi.runtime.entrypoint import experiment_main, freeze_subject_roles
from andi.runtime.records import (complete_evaluation, evaluation_execution, immutable_json,
                                  prepare_experiment_attempt, validated_attempt)
from andi.runtime.artifacts import read_json
from experiments.schedule_transfer import SCHEDULES, digest

CALIBRATION = '420d09dd266aa6cea478b4da775537db7f99330c36ea4f069dd2a3930260e49d'


def frozen_fits(path):
    if digest(path) != CALIBRATION:
        raise ValueError('Expected the completed E2 calibration-v2-e84bf85 artifact')
    record = read_json(path)
    mf5 = record['kernels'].index(5)
    return {name: [fit['thresholds'][mf5]] for name, fit in
            [('pooled', record), ('hyper', record['technique_fits']['hyper'])]}


def require_completed(directory):
    if not any(read_json(p)['status'] == 'completed' for p in (directory / 'events').glob('*.json')):
        raise ValueError(f'Incomplete producer: {directory}')


def read_replay_result(directory):
    require_completed(directory)
    meta = read_json(directory / 'evaluation.json')
    result = read_json(directory / 'results.json')
    recorded = read_json(directory / 'metrics.json')['metrics']
    if (meta['experiment'] != 'threshold_transfer' or meta['evaluation_id'] != result['evaluation_id']
            or recorded != result['metrics'] or result['calibration_sha256'] != CALIBRATION
            or any(recorded.get(k) != v for k, v in result['original'].items())
            or result['patients_sha256'] != digest(directory / 'patients.csv')):
        raise ValueError('Replay identity or patient output differs')
    return result


def score(config, root, protocol, subjects, schedule, fits, output):
    import numpy as np
    import torch
    from andi.data.brats import VOLUME_SHAPE, unpack_mask
    from andi.evaluation.evaluate import read_score_csv, score_maps
    from andi.evaluation.patients import patient_records, patient_writer
    from experiments.e1_inference import verify_map_arrays
    from experiments.e2_score import frozen_rows, summarize

    checkpoint = protocol['checkpoint']['id']
    configs = {schedule: SCHEDULES[schedule]}
    conf = OmegaConf.to_container(config.evaluation, resolve=True)
    label_digest = hashlib.sha256()
    scores = torch.empty((len(subjects), *VOLUME_SHAPE), dtype=torch.float32)
    labels = torch.empty_like(scores, dtype=torch.bool)
    times = []
    for row, subject in enumerate(subjects):
        path = root / 'maps' / f'{subject}.npz'
        with np.load(path, allow_pickle=False) as saved:
            case = {name: saved[name] for name in saved.files}
        verify_map_arrays(case, configs, path)
        label_digest.update(case['label'].tobytes())
        scores[row] = torch.from_numpy(case[schedule])
        labels[row] = torch.from_numpy(unpack_mask(case['label'], VOLUME_SHAPE))
        timing = read_json(path.with_suffix('.json'))
        if timing['subject'] != subject:
            raise ValueError('Timing record differs from map subject')
        times.append(timing['inference_s'])
    if not np.all(np.isfinite(times)) or min(times) <= 0:
        raise ValueError('Incomplete prediction timing')
    rows = list(frozen_rows(config, scores, labels, fits, subjects))
    with patient_writer(output / 'patients.csv', subjects) as writer:
        writer.writerows(rows)

        def collect(threshold, kernel, values, predictions, truth):
            if threshold == 'yen' and kernel == 5:
                paired = list(patient_records(subjects, output.name, checkpoint, threshold, kernel,
                                              values, predictions, truth))
                writer.writerows(paired)
                rows.extend(paired)

        score_maps(scores, labels, conf, patients=collect)
    metrics = summarize(rows, [5], fits)
    original = read_score_csv(conf, Path(conf['output_mf']))
    metrics.update(original)
    immutable_json(output / 'results.json', dict(producer=protocol, calibration_sha256=CALIBRATION,
                   schedule=schedule, median_prediction_s=float(np.median(times)), original=original,
                   preflight=config.experiment.preflight, evaluation_id=config.run.evaluation_id,
                   patients_sha256=digest(output / 'patients.csv'), labels_sha256=label_digest.hexdigest(),
                   metrics=metrics))
    complete_evaluation(output, metrics, output / 'patients.csv', {protocol['split']: len(subjects)})
    return metrics


def run(config, overrides, allocation):
    from andi.evaluation.author import author_development_test

    exp = config.experiment
    if config.run.experiment != 'threshold_transfer' or exp.action != 'replay' or type(exp.preflight) is not bool:
        raise ValueError('Select threshold replay with an explicit preflight setting')
    root = Path(exp.inference)
    protocol = read_json(root / 'protocol.json')
    split = protocol['split']
    if split not in ('val', 'test') or protocol['preflight'] != exp.preflight:
        raise ValueError('Select a matching inference split and preflight mode')
    development, test = author_development_test(config)
    subjects = development if split == 'val' else test
    if exp.preflight:
        if split != 'val':
            raise ValueError('Use validation for preflight')
        subjects = subjects[:1]
    freeze_subject_roles(config, {split: subjects})
    config.evaluation.path_to_csv = config.data.validation_split if split == 'val' else config.data.test_split
    config.experiment.checkpoint_id = protocol['checkpoint']['id']
    config.evaluation.model = protocol['config']['model']
    config.run.checkpoint_role = protocol['checkpoint']['role']
    config = validate(config, check_inputs=False)
    validate_author_settings(config.evaluation, overrides={'workers': 0})
    attempt = prepare_experiment_attempt(config, overrides, allocation)
    with validated_attempt(config, attempt) as outcome:
        require_completed(root)
        meta = read_json(root / 'attempt.json')
        done = read_json(root / 'completed.json')
        schedule = done['schedule']
        configs = {schedule: SCHEDULES[schedule]}
        if (read_json(root / 'maps/design.json') != dict(configs=configs, subjects=subjects)
                or protocol['subjects'] != subjects or done['subjects'] != len(subjects)
                or protocol['schedules'] != configs or protocol['draw_protocol'] != config.run.draw_protocol
                or protocol['seed'] != config.run.seed or config.data.path != protocol['config']['dataset_path']
                or meta['run_id'] != protocol['run_id'] or meta['attempt_id'] != protocol['attempt_id']
                or meta['source_revision'] != protocol['source']
                or Path(exp.inputs.anomaly_maps) != root / 'maps' or Path(exp.inputs.provenance) != root / 'protocol.json'
                or list(exp.kernels) != [5]):
            raise ValueError('Inference design or recorded identity differs')
        validate_author_settings(protocol['config'], overrides={'workers': 0})
        fits = frozen_fits(Path(exp.inputs.calibration))
        with evaluation_execution(attempt, config) as evaluation:
            metrics = score(config, root, protocol, subjects, schedule, fits, evaluation)
            outcome.update(evaluation=str(evaluation), metrics=metrics)


main = experiment_main('threshold_transfer', run)


if __name__ == '__main__':
    main()
