import argparse
import csv
from pathlib import Path
from statistics import mean

from andi.runtime.allocation import require_allocation
from andi.runtime.artifacts import read_json, write_json
from experiments.schedule_transfer import RELEASE, SCHEDULES, digest, external_output
from experiments.threshold_transfer import CALIBRATION

TIMING = 'ee25db3401140bedfcf799dc913427aae8bc8c3a6320ca218b75a6cc038d3255'
METHODS = ('yen+dilation', 'pooled/frozen-raw+dilation', 'hyper/frozen-raw+dilation')


def read_cell(path):
    result = read_json(path / 'results.json')
    producer = result['producer']
    schedule = result['schedule']
    if (producer.get('split', 'test') != 'test' or result['calibration_sha256'] != CALIBRATION
            or producer['schedules'] != {schedule: SCHEDULES[schedule]}):
        raise ValueError(f'Incompatible test replay: {path}')
    patients = {method: [] for method in METHODS}
    with (path / 'patients.csv').open() as stream:
        for row in csv.DictReader(stream):
            method = row['threshold_method']
            if method in patients and row['filter'] == '5':
                if row['checkpoint_id'] != producer['checkpoint']['id']:
                    raise ValueError('Patient checkpoint mismatch')
                patients[method].append(row)
    for rows in patients.values():
        if [r['subject_id'] for r in rows] != producer['subjects']:
            raise ValueError(f'Incomplete paired patient rows: {path}')
    return result, patients


def paired(rows, reference, metric):
    pairs = [(float(r[metric]), float(c[metric])) for r, c in zip(rows, reference)
             if r[metric] and c[metric]]
    if not pairs:
        return dict(n=0, mean=None, mean_delta=None)
    if any(not 0 <= v <= 1 for pair in pairs for v in pair):
        raise ValueError('Invalid patient metric')
    return dict(n=len(pairs), mean=mean(v for v, _ in pairs), mean_delta=mean(v-c for v, c in pairs))


def combine(paths, timing):
    if digest(timing) != TIMING:
        raise ValueError('Expected the verified E1 eight-subject component-summary.csv')
    with timing.open() as stream:
        history = {r['candidate']: r for r in csv.DictReader(stream)}
    cells = {}
    for path in paths:
        result, rows = read_cell(path)
        key = result['producer']['checkpoint']['sha256'], result['schedule']
        if key in cells:
            raise ValueError('Duplicate checkpoint and schedule')
        cells[key] = result, rows
    baseline, controls = cells[RELEASE, 'baseline']
    for checkpoint, _ in cells:
        if any((checkpoint, schedule) not in cells for schedule in SCHEDULES):
            raise ValueError('Each included checkpoint needs all five schedules')
    output = []
    for (checkpoint, schedule), (result, methods) in cells.items():
        producer = result['producer']
        if (producer['subjects'] != baseline['producer']['subjects'] or
                producer['config']['dataset_path'] != baseline['producer']['config']['dataset_path']):
            raise ValueError('Pair only identical ordered cohorts and datasets')
        for method, patients in methods.items():
            row = dict(checkpoint=producer['checkpoint'], schedule=schedule, threshold=method,
                       pooled_ap=result['original']['auprc'], median_prediction_s=result['median_prediction_s'])
            for metric in ('dice', 'fpr', 'recall', 'precision'):
                row[metric] = paired(patients, controls['yen+dilation'], metric)
                row[metric + '_vs_same_map_yen'] = paired(patients, methods['yen+dilation'], metric)
            row['historical_released_yen_timing'] = {field: float(history[schedule][field]) for field in
                                                     ('unet_speedup', 'overall_speedup', 'uninstrumented_total_s')}
            output.append(row)
    return output


def main():
    parser = argparse.ArgumentParser(description='Combine all frozen test cells against released dense Yen')
    parser.add_argument('--replays', type=Path, nargs='+', required=True)
    parser.add_argument('--e1-component-summary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    allocation = require_allocation()
    results = combine(args.replays, args.e1_component_summary)
    output = external_output(args.output)
    write_json(output / 'comparison.json', dict(allocation=allocation, replays=list(map(str, args.replays)),
               e1_timing_sha256=TIMING, comparisons=results))


if __name__ == '__main__':
    main()
