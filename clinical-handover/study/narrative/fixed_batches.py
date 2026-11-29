"""Package frozen sources as smaller, individually matchable teacher-prediction batches."""

import argparse
from pathlib import Path
from types import SimpleNamespace

from cloud_inputs import STUDENTS, build
from distil_jobs import identity
from label_batches import dump, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('partitions', nargs='+', type=identity)
    parser.add_argument('--size', type=int, default=128)
    args = parser.parse_args()
    if not 1 <= args.size <= 1000:
        parser.error('Use a batch size between 1 and 1000.')
    for original in args.partitions:
        source = args.run_dir / 'partitions' / original
        pairs = list(zip(rows(source/'manifest.jsonl'), rows(source/'inputs.jsonl'), strict=True))
        for start in range(0, len(pairs), args.size):
            name = f'fixed-{original}-{start // args.size + 1:02d}'
            folder = args.run_dir / 'partitions' / name
            folder.mkdir(parents=True, exist_ok=False)
            chunk = pairs[start:start + args.size]
            dump(folder/'manifest.jsonl', [meta for meta, note in chunk])
            dump(folder/'inputs.jsonl', [note for meta, note in chunk])
            build(SimpleNamespace(output=args.run_dir/'bundles'/name, student=STUDENTS[-1], split='train',
                                  train=None, test=None, traces=None, teacher_inputs=folder/'inputs.jsonl'))
            print(name, len(chunk))


if __name__ == '__main__':
    main()
