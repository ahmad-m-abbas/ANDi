import csv
from math import isfinite
from statistics import mean

from andi.evaluation.author import author_split
from andi.runtime.configuration import AUTHOR_DRAW_PROTOCOL, absolute_path, validate, validate_author_settings
from andi.runtime.entrypoint import experiment_main, freeze_subject_roles
from andi.runtime.records import (
    complete_evaluation, evaluation_execution, immutable_json, prepare_experiment_attempt, validated_attempt,
)
from experiments.schedule_transfer import RELEASE, SCHEDULES, digest
from experiments.threshold_transfer import CALIBRATION, read_replay_result

TIMING = 'ee25db3401140bedfcf799dc913427aae8bc8c3a6320ca218b75a6cc038d3255'
METHODS = ('yen+dilation', 'pooled/frozen-raw+dilation', 'hyper/frozen-raw+dilation')
METRICS = ('dice', 'fpr', 'recall', 'precision')


def read_cell(path, subjects, dataset):
    result = read_replay_result(path)
    producer = result['producer']
    schedule = result['schedule']
    conf = producer['config']
    validate_author_settings(conf, allow_worker_override=True)
    if (result['preflight'] or producer['split'] != 'test' or producer['subjects'] != subjects
            or result['calibration_sha256'] != CALIBRATION or conf['dataset_path'] != dataset
            or producer['draw_protocol'] != AUTHOR_DRAW_PROTOCOL or producer['seed'] != 73
            or producer['schedules'] != {schedule: SCHEDULES[schedule]}):
        raise ValueError(f'Incompatible test replay: {path}')
    seconds = result['median_prediction_s']
    ap = result['original']['auprc']
    if not isfinite(seconds) or seconds <= 0 or not 0 <= ap <= 1:
        raise ValueError(f'Invalid prediction timing or pooled AP: {path}')
    patients = {method: [] for method in METHODS}
    with (path / 'patients.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            method = row['threshold_method']
            if method in patients and row['filter'] == '5':
                if (row['checkpoint_id'] != producer['checkpoint']['id']
                        or row['evaluation_id'] != result['evaluation_id']):
                    raise ValueError('Patient checkpoint or evaluation identity differs')
                patients[method].append(row)
    for rows in patients.values():
        if [r['subject_id'] for r in rows] != subjects:
            raise ValueError(f'Incomplete ordered MF5 patient rows: {path}')
        for row in rows:
            for metric in METRICS:
                if row[metric] and not 0 <= float(row[metric]) <= 1:
                    raise ValueError(f'Invalid patient {metric}: {path}')
    return result, patients


def read_matrix(paths, subjects, dataset):
    cells = {}
    identities = {}
    controls = {}
    for path in paths:
        result, rows = read_cell(path, subjects, dataset)
        producer = result['producer']
        checkpoint = producer['checkpoint']
        key = checkpoint['sha256']
        cell = key, result['schedule']
        if cell in cells or identities.setdefault(key, checkpoint) != checkpoint:
            raise ValueError('Duplicate cell or inconsistent checkpoint identity across schedules')
        if key != RELEASE:
            candidate, control, released = producer['selection']
            if released['sha256'] != RELEASE or key not in (candidate['sha256'], control['sha256']):
                raise ValueError('Transfer eligibility differs from checkpoint identity')
            if key == candidate['sha256']:
                matched = control['sha256']
                if matched == key or controls.setdefault(key, matched) != matched:
                    raise ValueError('Candidate has inconsistent matched controls')
        cells[cell] = result, rows
    if RELEASE not in identities or any((ckpt, s) not in cells for ckpt in identities for s in SCHEDULES):
        raise ValueError('Each checkpoint and the released reference require all five schedules')
    if set(controls.values()) - identities.keys() or set(identities) - {RELEASE, *controls, *controls.values()}:
        raise ValueError('Include every eligible candidate and its matched control')
    baseline = cells[RELEASE, 'baseline'][0]
    for result, _ in cells.values():
        if (result['labels_sha256'] != baseline['labels_sha256']
                or result['producer']['backend'] != baseline['producer']['backend']):
            raise ValueError('All cells must share ordered labels and the inference backend')
    return cells, controls


def comparisons(cells, controls):
    common = {}
    for metric in METRICS:
        rows = [method for _, methods in cells.values() for method in methods.values()]
        common[metric] = [i for i, patient in enumerate(zip(*rows)) if all(r[metric] for r in patient)]
    output = []
    for (checkpoint, schedule), (result, methods) in sorted(cells.items()):
        for method, patients in methods.items():
            references = dict(released_dense_yen=(RELEASE, 'baseline', METHODS[0]),
                              same_map_yen=(checkpoint, schedule, METHODS[0]),
                              same_checkpoint_dense=(checkpoint, 'baseline', method),
                              released_same_schedule=(RELEASE, schedule, method))
            if checkpoint in controls:
                references['matched_control'] = (controls[checkpoint], schedule, method)
            metrics = {}
            for metric in METRICS:
                values = [float(p[metric]) for p in patients if p[metric]]
                indices = common[metric]
                deltas = {}
                for contrast, (ckpt, name, rule) in references.items():
                    reference = cells[ckpt, name][1][rule]
                    deltas[contrast] = (mean(float(patients[i][metric]) - float(reference[i][metric])
                                             for i in indices) if indices else None)
                metrics[metric] = dict(mean=mean(values) if values else None, defined_n=len(values),
                                       common_n=len(indices), paired_mean_delta=deltas)
            output.append(dict(checkpoint=result['producer']['checkpoint'], schedule=schedule, method=method,
                               pooled_ap=result['original']['auprc'], median_prediction_s=result['median_prediction_s'],
                               metrics=metrics))
    return output


def run(config, overrides, allocation):
    subjects = author_split(config.data.test_split, 'scans_test.csv', 251)
    freeze_subject_roles(config, {'test': subjects})
    config = validate(config, check_inputs=False)
    exp = config.experiment
    if (config.run.experiment != 'paired_inference_results' or exp.action != 'compare'
            or config.run.seed != 73 or config.run.draw_protocol != AUTHOR_DRAW_PROTOCOL
            or type(exp.preflight) is not bool):
        raise ValueError('Select the frozen paired inference comparison')
    attempt = prepare_experiment_attempt(config, overrides, allocation)
    with validated_attempt(config, attempt) as outcome:
        paths = [absolute_path(p) for p in exp.replays]
        timing = absolute_path(exp.e1_component_summary)
        if digest(timing) != TIMING:
            raise ValueError('Expected the verified E1 eight-subject component-summary.csv')
        with timing.open(newline='') as stream:
            history = {r['candidate']: {k: float(r[k]) for k in ('unet_speedup', 'overall_speedup',
                       'uninstrumented_prediction_s', 'uninstrumented_total_s')} for r in csv.DictReader(stream)}
        cells, controls = read_matrix(paths, subjects, config.data.path)
        outcome['progress'] = dict(subjects=len(subjects), maps=len(cells), cells=len(cells) * len(METHODS))
        if exp.preflight:
            return
        with evaluation_execution(attempt, config) as evaluation:
            results = comparisons(cells, controls)
            immutable_json(evaluation / 'comparison.json', dict(comparisons=results, replays=[str(p) for p in paths],
                           matched_controls=controls, historical_released_yen_timing=history, timing_sha256=TIMING))
            patient_file = evaluation / 'patients.csv'
            with patient_file.open('x', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=('subject_id', 'schedule', 'threshold_method',
                    'checkpoint_sha256', 'replay_evaluation_id', *METRICS))
                writer.writeheader()
                for (ckpt, schedule), (result, methods) in sorted(cells.items()):
                    for method, rows in methods.items():
                        for row in rows:
                            writer.writerow(dict(subject_id=row['subject_id'], schedule=schedule, threshold_method=method,
                                checkpoint_sha256=ckpt, replay_evaluation_id=result['evaluation_id'],
                                **{key: row[key] for key in METRICS}))
            metrics = dict(checkpoints=len(cells) // len(SCHEDULES), comparisons=len(results))
            complete_evaluation(evaluation, metrics, patient_file, dict(test=len(subjects)))
            outcome.update(evaluation=str(evaluation), metrics=metrics)


main = experiment_main('paired_inference_results', run)


if __name__ == '__main__':
    main()
