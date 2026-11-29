"""Quote or run independent factual reviews for one group of prepared scaling batches."""

import argparse
from decimal import Decimal
import json
from pathlib import Path
import subprocess
import sys

from screen import DEFAULT_RUN, NARRATIVE, QUALITY_MODEL, identity, read, reconcile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['quote', 'run', 'reconcile', 'finish-labels'])
    parser.add_argument('batches', nargs='+', type=identity)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    if len(set(args.batches)) != len(args.batches):
        parser.error('Duplicate source batch')
    run = args.run_dir.resolve()
    receipts = run / 'receipts'
    def wave(action, batch, *options, check=True):
        command = [sys.executable, '-B', str(NARRATIVE / 'wave.py'), action, *batch, '--run-dir', str(run), *options]
        subprocess.run(command, check=check)

    quality = run / 'scaling' / 'quality'

    if args.action == 'finish-labels':
        wave('watch', args.batches, '--operation', 'teacher', check=False)
        failed = []
        for key in args.batches:
            if (run / 'downloads' / key / 'export-manifest.json').exists():
                continue
            terminal = read(receipts / f'{key}-terminal.json')
            if (terminal['job_id'] != read(receipts / f'{key}-job.json')['id']
                    or terminal['status'] not in {'JOB_FAILED', 'JOB_FAILURE'}):
                raise ValueError(f'{key}: teacher output missing without confirmed native failure')
            failed.append(key)
        retries, new = [], []
        for key in failed:
            alias = key + '-retry'
            retries.append(alias)
            if not (receipts / f'{alias}-job.json').exists():
                request = read(receipts / f'{key}-request.json')
                if set(request) != {'operation', 'parent'} or request['operation'] != 'teacher':
                    raise ValueError(f'{key}: expected the original fixed-input teacher request')
                wave('quote', [alias], '--operation', 'teacher', '--parent', request['parent'])
                new.append(alias)
        if new:
            total = sum(Decimal(str(read(receipts / f'{key}-quote.json')['price']['usd'])) for key in new)
            wave('submit', new, '--max-total', str(total))
        if retries:
            wave('watch', retries, '--operation', 'teacher')
        subprocess.run([sys.executable, '-B', str(Path(__file__).with_name('screen.py')),
                        'prepare', *args.batches, '--run', str(run)], check=True)
        args.batches = [key for key in args.batches if
                        (run / 'scaling/checked/labels' / key / 'accepted.jsonl').stat().st_size]
        if not args.batches:
            return

    names = ['gate-' + name for name in args.batches]

    def submit(batch):
        if not batch:
            return
        wave('upload', batch, '--quality-dir', str(quality))
        new = [key for key in batch if not (receipts / f'{key}-job.json').exists()]
        if new:
            wave('quote', new, '--operation', 'teacher')
        total = sum((Decimal(str(read(receipts / f'{key}-quote.json')['price']['usd'])) for key in new), Decimal(0))
        print(json.dumps({'new_review_jobs': len(new), 'submitted_if_run_usd': str(total)}), flush=True)
        if new and args.action != 'quote':
            wave('submit', new, '--max-total', str(total))

    if args.action != 'reconcile':
        for name in names:
            record = read(quality / name / 'summary.json')
            if record['model'] != QUALITY_MODEL or record['rows'] < 1:
                raise ValueError(f'{name}: expected an independent training-target review packet')
        submit(names)
        if args.action == 'quote':
            return
    # The following validation reads the actual terminal receipts for any failed job.
    wave('watch', names, '--operation', 'teacher', check=False)
    candidates = {key: run / 'scaling/checked/labels' / key / 'accepted.jsonl' for key in args.batches}
    again = []
    for key, rows in candidates.items():
        result = reconcile(run, 'retry', key, rows)
        if result['retry_rows']:
            again.append('gate-' + key + '-retry')
    if again:
        submit(again)
        wave('watch', again, '--operation', 'teacher', check=False)
    for key, rows in candidates.items():
        print(json.dumps(reconcile(run, 'finalize', key, rows)), flush=True)


if __name__ == '__main__':
    main()
