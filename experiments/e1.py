import argparse
from pathlib import Path

from experiments.e1_pipeline import REPO, STEPS, load_config, prepare_run, verify_configuration


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=STEPS)
    parser.add_argument('--config', type=Path, default=REPO / 'conf/e1.yml')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--candidate')
    parser.add_argument('--discard-maps', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    conf = load_config(args)
    verify_configuration(args, conf)
    prepare_run(args, conf)
    STEPS[args.stage](args, conf)


if __name__ == '__main__':
    main()
