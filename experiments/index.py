import argparse
from pathlib import Path

from andi.runtime.records import update_index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('records', nargs='+', type=Path)
    parser.add_argument('--index', type=Path, required=True)
    args = parser.parse_args()
    print(update_index([path.resolve() for path in args.records], args.index.resolve()))


if __name__ == '__main__':
    main()
