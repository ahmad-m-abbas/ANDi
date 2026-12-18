import argparse
from pathlib import Path

from andi.runtime.records import update_index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('records', nargs='+', type=Path)
    parser.add_argument('--index', type=Path, default=Path('/Users/ahmadabbas/Desktop/Masters/ANDi-run-records/index.csv'))
    args = parser.parse_args()
    print(update_index(args.records, args.index))


if __name__ == '__main__':
    main()
