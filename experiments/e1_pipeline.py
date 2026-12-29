from pathlib import Path

import numpy as np
import torch
import yaml

from andi.evaluation.evaluate import cached_scores, load_model, score_saved_maps
from andi.runtime.artifacts import ensure_json, read_json, write_json
from experiments.e1_inference import candidate_preflight, SHAPE, infer, preflight, subject_ids, timing, verify_saved_maps
from experiments.e1_selection import candidates

REPO = Path(__file__).resolve().parents[1]
TEST_STEPS = {'test', 'score', 'timing', 'candidate-test', 'candidate-score', 'components'}


def load_config(args):
    conf = yaml.safe_load((REPO / 'conf/eval.yml').read_text())
    conf.update(yaml.safe_load(args.config.read_text()))
    if args.data is not None:
        conf['dataset_path'] = str(args.data)
    if args.checkpoint is not None:
        conf['model'] = str(args.checkpoint)
    for key in ('dataset_path', 'model'):
        if not conf.get(key):
            raise ValueError(f'Configure {key} in the E1 YAML')
        conf[key] = resolve_path(conf[key])
    if set(conf.get('split_csvs', {})) != {'val', 'test'}:
        raise ValueError('Configure val and test split_csvs in the E1 YAML')
    conf['split_csvs'] = {split: resolve_path(path) for split, path in conf['split_csvs'].items()}
    conf['workers'] = 0
    return conf


def resolve_path(path):
    path = Path(path).expanduser()
    return str((path if path.is_absolute() else REPO / path).resolve())


def verify_range(conf):
    if not 1 <= conf['start'] < conf['stop'] <= conf['noise_steps']:
        raise ValueError('Range must stay within supported t=1..999')
    if any(not 2 <= k <= conf['stop'] - conf['start'] for k in conf['budgets']):
        raise ValueError('Invalid subset budget')


def verify_author_protocol(conf):
    if conf['seed'] != 73 or conf['size_splits'] != SHAPE[-1] or conf['pyramid'] or conf['simplex']:
        raise ValueError('E1 requires author global seed73, full-volume batches and Gaussian inference noise')


def verify_subject_counts(conf):
    if not 1 <= conf['calibration_subjects'] < 62 or not 1 <= conf['timing_subjects'] <= 251:
        raise ValueError('Invalid subject count')


def verify_output(args):
    args.output = args.output.resolve()
    if args.output == REPO or REPO in args.output.parents:
        raise ValueError('Output must be outside the source checkout')
    if not 0 <= args.shard < args.shards:
        raise ValueError('Invalid shard')


def verify_configuration(args, conf):
    if getattr(args, 'resume', False) and args.stage != 'select':
        raise ValueError('CSV resume is supported only for validation selection')
    if args.discard_maps and args.stage != 'candidate-score':
        raise ValueError('--discard-maps requires candidate-score')
    verify_range(conf)
    verify_author_protocol(conf)
    verify_subject_counts(conf)
    verify_output(args)


def prepare_run(args, conf):
    split = 'test' if args.stage in TEST_STEPS else 'val'
    subject_ids(conf, split)
    ensure_json(args.output / 'protocol.json', dict(
        config=conf, rng='author global seed73; ordered split; descending timesteps; original full-volume strides',
    ))
    conf['path_to_csv'] = conf['split_csvs'][split]
    torch.set_num_threads(4)


def prepare_inference(conf, output):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    torch.manual_seed(conf['seed'])
    model, diffusion = load_model(conf, torch.device('cuda', 0))
    ensure_json(output / 'backend.json', dict(
        gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
        cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
    ))
    return model, diffusion


def run_preflight(args, conf):
    model, diffusion = prepare_inference(conf, args.output)
    preflight(conf, model, diffusion, args.output)


def fit_correlation(directory, subjects, count):
    logs = []
    for subject in subjects:
        with np.load(directory / f'{subject}.npz', allow_pickle=False) as saved:
            logs.append(saved['logs'].reshape(count, -1))
    logs = np.maximum(np.concatenate(logs, axis=1), np.log(1e-30))
    correlation = np.corrcoef(logs)
    if not np.isfinite(correlation).all():
        raise ValueError('Nonfinite residual correlation')
    return correlation


def run_calibrate(args, conf):
    model, diffusion = prepare_inference(conf, args.output)
    subjects = subject_ids(conf, 'val')[:conf['calibration_subjects']]
    base = list(range(conf['start'], conf['stop']))
    infer(conf, model, diffusion, args.output / 'calibration', 'val', subjects, {'baseline': base}, True)
    correlation = fit_correlation(args.output / 'calibration', subjects, len(base))
    alpha = diffusion.alpha_hat.cpu().numpy().astype(np.float64)
    configs, groups = candidates(conf, alpha, correlation)
    ensure_json(args.output / 'candidates.json', dict(configs=configs, groups=groups, fitting_subjects=subjects))


def run_validate(args, conf):
    model, diffusion = prepare_inference(conf, args.output)
    design = read_json(args.output / 'candidates.json')
    subjects = subject_ids(conf, 'val')[conf['calibration_subjects']:]
    infer(conf, model, diffusion, args.output / 'validation', 'val', subjects, design['configs'])


def freeze_selection(conf, design, subjects, results):
    winners = {group: max(names, key=lambda n: (results[n]['5']['auprc'], results[n]['5']['dice']))
               for group, names in design['groups'].items()}
    configs = {'baseline': list(range(conf['start'], conf['stop']))}
    for name in winners.values():
        if design['configs'][name] not in configs.values():
            configs[name] = design['configs'][name]
    return dict(selection='Maximum validation MF5 AP, then Yen+dilation mean Dice',
                validation_subjects=subjects, fitting_subjects=design['fitting_subjects'],
                winners=winners, configs=configs)


def run_select(args, conf):
    design = read_json(args.output / 'candidates.json')
    subjects = subject_ids(conf, 'val')[conf['calibration_subjects']:]
    if read_json(args.output / 'validation/design.json') != dict(subjects=subjects, configs=design['configs']):
        raise ValueError('Validation subjects or schedules differ from the saved scoring design')
    if design['fitting_subjects'] != subject_ids(conf, 'val')[:conf['calibration_subjects']]:
        raise ValueError('Correlation fitting subjects differ from the saved design')
    results = score_saved_maps(conf, args.output / 'validation', subjects, design['configs'],
                               args.output / 'validation/metrics', SHAPE, kernels=(5,),
                               resume=getattr(args, 'resume', False))
    ensure_json(args.output / 'frozen.json', freeze_selection(conf, design, subjects, results))


def load_frozen_test_design(conf, output):
    frozen = read_json(output / 'frozen.json')
    subjects = subject_ids(conf, 'test')
    if set(subjects) & set(frozen['validation_subjects'] + frozen['fitting_subjects']):
        raise ValueError('Overlapping fit/selection/test subjects')
    return subjects, frozen['configs']


def run_test(args, conf):
    subjects, configs = load_frozen_test_design(conf, args.output)
    chosen = np.array_split(subjects, args.shards)[args.shard].tolist()
    if not chosen:
        raise ValueError('Empty shard')
    model, diffusion = prepare_inference(conf, args.output)
    infer(conf, model, diffusion, args.output / f'test-shard-{args.shard}-of-{args.shards}', 'test', chosen, configs)


def verify_test_shards(output, subjects, configs):
    shards, seen = [], set()
    for root in output.glob('test-shard-*-of-*'):
        design = read_json(root / 'design.json')
        if (not design['subjects'] or len(set(design['subjects'])) != len(design['subjects'])
                or design['configs'] != configs or seen.intersection(design['subjects'])):
            raise ValueError('Incompatible or overlapping test shards')
        if set(design['subjects']) - set(subjects):
            raise ValueError('Unexpected test subject')
        for subject in design['subjects']:
            verify_saved_maps(root / f'{subject}.npz', configs)
        seen.update(design['subjects'])
        shards.append((root, design['subjects']))
    if seen != set(subjects):
        raise ValueError('Incomplete test coverage')
    return shards


def link_test_maps(output, shards):
    destination = output / 'test'
    destination.mkdir(exist_ok=True)
    for root, subjects in shards:
        for subject in subjects:
            source = root / f'{subject}.npz'
            target = destination / source.name
            if target.exists() or target.is_symlink():
                if not target.is_symlink() or target.resolve() != source.resolve():
                    raise ValueError('Existing test link points to another shard')
            else:
                target.symlink_to(source)


def run_score(args, conf):
    subjects, configs = load_frozen_test_design(conf, args.output)
    shards = verify_test_shards(args.output, subjects, configs)
    link_test_maps(args.output, shards)
    score_saved_maps(conf, args.output / 'test', subjects, configs, args.output / 'test/metrics', SHAPE)


def run_timing(args, conf):
    subjects, configs = load_frozen_test_design(conf, args.output)
    model, diffusion = prepare_inference(conf, args.output)
    timing(conf, model, diffusion, args.output, configs, subjects)


STEPS = {
    'preflight': run_preflight,
    'calibrate': run_calibrate,
    'validate': run_validate,
    'select': run_select,
    'test': run_test,
    'score': run_score,
    'timing': run_timing,
}


def candidate_design(args, conf):
    design = read_json(args.output / 'candidates.json')
    frozen = read_json(args.output / 'frozen.json')
    if design['fitting_subjects'] != frozen['fitting_subjects']:
        raise ValueError('Different calibration subjects')
    for name, steps in frozen['configs'].items():
        if design['configs'][name] != steps:
            raise ValueError('Primary selection changed')
    if args.candidate not in design['configs']:
        raise ValueError('Choose an existing candidate from candidates.json')
    subjects, _ = load_frozen_test_design(conf, args.output)
    configs = {args.candidate: design['configs'][args.candidate]}
    root = args.output / 'candidate-runs' / args.candidate
    ensure_json(root / 'design.json', dict(subjects=subjects, configs=configs))
    return root, subjects, configs


def run_candidate_test(args, conf):
    root, subjects, configs = candidate_design(args, conf)
    model, diffusion = prepare_inference(conf, args.output)
    infer(conf, model, diffusion, root / 'maps', 'test', subjects, configs, sparse=True)


def run_candidate_score(args, conf):
    root, subjects, configs = candidate_design(args, conf)
    design = dict(subjects=subjects, configs=configs)
    if read_json(root / 'maps/design.json') != design:
        raise ValueError('Candidate map coverage differs')
    for subject in subjects:
        verify_saved_maps(root / 'maps' / f'{subject}.npz', configs)
    results = score_saved_maps(conf, root / 'maps', subjects, configs, root / 'metrics', SHAPE)
    verified = cached_scores(conf, root / 'metrics' / args.candidate, (3, 5))
    if verified != results[args.candidate]:
        raise ValueError('Score CSV verification failed; maps retained')
    write_json(root / 'complete.json', dict(design=design, results=results))
    if args.discard_maps:
        for subject in subjects:
            (root / 'maps' / f'{subject}.npz').unlink()
        write_json(root / 'maps-discarded.json', dict(subjects=subjects))


def run_candidate_preflight(args, conf):
    model, diffusion = prepare_inference(conf, args.output)
    candidate_preflight(conf, model, diffusion, args.output)


STEPS.update({'candidate-test': run_candidate_test, 'candidate-score': run_candidate_score,
              'candidate-preflight': run_candidate_preflight})


from experiments.e1_ranges import run_range_pilot_cpu, run_range_pilot_gpu

STEPS.update({'range-pilot-gpu': run_range_pilot_gpu, 'range-pilot-cpu': run_range_pilot_cpu})

from experiments.e1_ranges import run_range_gpu, run_range_cpu

STEPS.update({'range-gpu': run_range_gpu, 'range-cpu': run_range_cpu})

from experiments.e1_components import run_components

STEPS['components'] = run_components
