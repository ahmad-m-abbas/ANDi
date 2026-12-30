import argparse
import hashlib
from pathlib import Path
import subprocess

from andi.runtime.allocation import require_allocation, single_cuda_environment
from andi.runtime.artifacts import read_json, write_json

ROOT = Path(__file__).resolve().parents[1]
SCHEDULES = read_json(ROOT / 'conf/transfer/schedules.json')
RELEASE = 'ff76a1fadd74e839fea6d993f0b17b1e830d1a0bf127ef2f2e1e10afd92216bb'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def external_output(path):
    path = path.resolve()
    if path == ROOT or ROOT in path.parents:
        raise ValueError('Use a new external output directory')
    path.mkdir(parents=True, exist_ok=False)
    return path


def checkpoint_identity(args):
    if digest(args.checkpoint) != RELEASE:
        raise ValueError('Released EMA digest differs')
    return dict(id='released-ema-232', sha256=RELEASE, role='released')


def main():
    parser = argparse.ArgumentParser(description='Run one frozen E1 schedule with paired Gaussian draws')
    parser.add_argument('--schedule', required=True, choices=SCHEDULES)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    args = parser.parse_args()
    allocation = require_allocation()
    backend = single_cuda_environment()
    identity = checkpoint_identity(args)
    from experiments.e1_pipeline import load_config, prepare_inference, verify_author_protocol
    from experiments.e1_inference import infer, subject_ids

    args.config = ROOT / 'conf/e1.yml'
    conf = load_config(args)
    verify_author_protocol(conf)
    conf['path_to_csv'] = conf['split_csvs']['test']
    subjects = subject_ids(conf, 'test')
    configs = {args.schedule: SCHEDULES[args.schedule]}
    output = external_output(args.output)
    source = subprocess.check_output(['git', '-C', ROOT, 'rev-parse', 'HEAD'], text=True).strip()
    protocol = dict(config=conf, source=source, allocation=allocation, backend=backend,
                    checkpoint=identity, subjects=subjects, schedules=configs, seed=73,
                    draw_protocol='author-global-155-slices')
    write_json(output / 'protocol.json', protocol)
    model, diffusion = prepare_inference(conf, output)
    infer(conf, model, diffusion, output / 'maps', 'test', subjects, configs, sparse=True)
    write_json(output / 'completed.json', dict(subjects=len(subjects), schedule=args.schedule))


if __name__ == '__main__':
    main()
