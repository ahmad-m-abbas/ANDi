import argparse
from pathlib import Path

from andi.runtime.allocation import require_allocation
from andi.runtime.artifacts import read_json, write_json
from experiments.schedule_transfer import ROOT, SCHEDULES, digest, external_output

CALIBRATION = '420d09dd266aa6cea478b4da775537db7f99330c36ea4f069dd2a3930260e49d'


def frozen_fits(path):
    if digest(path) != CALIBRATION:
        raise ValueError('Expected the completed E2 calibration-v2-e84bf85 artifact')
    record = read_json(path)
    mf5 = record['kernels'].index(5)
    return {name: [fit['thresholds'][mf5]] for name, fit in
            [('pooled', record), ('hyper', record['technique_fits']['hyper'])]}


def replay(root, calibration, destination, allocation):
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from andi.data.brats import VOLUME_SHAPE, unpack_mask
    from andi.evaluation.evaluate import read_score_csv, score_maps
    from andi.evaluation.patients import patient_records, patient_writer
    from experiments.e1_inference import subject_ids, verify_saved_maps
    from experiments.e2_score import frozen_rows, summarize

    fits = frozen_fits(calibration)
    protocol = read_json(root / 'protocol.json')
    conf = protocol['config'].copy()
    split = protocol.get('split', 'test')
    if split not in ('val', 'test'):
        raise ValueError('Unsupported transfer split')
    subjects = subject_ids({'split_csvs': {split: ROOT / f'splits/BraTS21/scans_{split}.csv'}}, split)
    schedule = read_json(root / 'completed.json')['schedule']
    configs = {schedule: SCHEDULES[schedule]}
    design = read_json(root / 'maps/design.json')
    if (design != dict(configs=configs, subjects=subjects) or protocol['schedules'] != configs
            or protocol['subjects'] != subjects or protocol['draw_protocol'] != 'author-global-155-slices'
            or protocol['seed'] != 73):
        raise ValueError('Map producer differs from the frozen schedule or ordered cohort')
    output = external_output(destination)
    checkpoint = protocol['checkpoint']['id']
    config = OmegaConf.create(dict(run=dict(subjects=dict(test=subjects), evaluation_id=output.name),
                                   experiment=dict(kernels=[5], checkpoint_id=checkpoint), evaluation=conf))
    scores = torch.empty((len(subjects), *VOLUME_SHAPE), dtype=torch.float32)
    labels = torch.empty_like(scores, dtype=torch.bool)
    times = []
    for row, subject in enumerate(subjects):
        path = root / 'maps' / f'{subject}.npz'
        verify_saved_maps(path, configs)
        with np.load(path, allow_pickle=False) as case:
            scores[row] = torch.from_numpy(case[schedule])
            labels[row] = torch.from_numpy(unpack_mask(case['label'], VOLUME_SHAPE))
        times.append(read_json(path.with_suffix('.json'))['inference_s'])
    if not np.all(np.isfinite(times)) or min(times) <= 0:
        raise ValueError('Incomplete prediction timing')
    conf.update(output=str(output / 'ANDi.csv'), output_mf=str(output / 'ANDi_mf5.csv'), kernel_size=5)
    rows = list(frozen_rows(config, scores, labels, fits))
    with patient_writer(output / 'patients.csv', subjects) as writer:
        writer.writerows(rows)

        def collect(threshold, kernel, values, predictions, truth):
            if threshold == 'yen' and kernel == 5:
                paired = list(patient_records(subjects, output.name, checkpoint, threshold, kernel,
                                              values, predictions, truth))
                writer.writerows(paired)
                rows.extend(paired)

        score_maps(scores, labels, conf, patients=collect)
    write_json(output / 'results.json', dict(producer=protocol, calibration_sha256=CALIBRATION,
               allocation=allocation, schedule=schedule, median_prediction_s=float(np.median(times)),
               original=read_score_csv(conf, output / 'ANDi_mf5.csv'), metrics=summarize(rows, [5], fits)))


def main():
    parser = argparse.ArgumentParser(description='Replay frozen pooled and hyperintense E2 thresholds against Yen')
    parser.add_argument('--inference', required=True, type=Path)
    parser.add_argument('--calibration', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    replay(args.inference, args.calibration, args.output, require_allocation())


if __name__ == '__main__':
    main()
