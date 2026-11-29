"""Price or launch a set of independent Distil jobs, sharing one prepaid balance."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import json
from pathlib import Path
import subprocess
import sys
import time

from distil_jobs import DEFAULT_RUN, OPERATIONS, cli, identity, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['upload','quote','submit','status','collect','watch'])
    parser.add_argument('names', nargs='+', type=identity)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--operation', choices=OPERATIONS)
    parser.add_argument('--parent', help='Common uploaded dataset ID for a model cohort')
    parser.add_argument('--config-dir', type=Path, help='Directory of complete NAME.yaml config overrides')
    bundles = parser.add_mutually_exclusive_group()
    bundles.add_argument('--quality-dir', type=Path, help='Upload quality-review bundles from DIR/NAME/dataset')
    bundles.add_argument('--bundle-dir', type=Path, help='Upload native bundles from DIR/NAME')
    parser.add_argument('--max-total', type=Decimal, help='Maximum combined price of this wave in USD')
    args = parser.parse_args()
    run = args.run_dir.resolve()
    receipts = run / 'receipts'
    if len(set(args.names)) != len(args.names):
        parser.error('Duplicate job name')
    if args.action in ('quote', 'status', 'collect', 'watch') and not args.operation:
        parser.error('Specify --operation')
    if (args.quality_dir or args.bundle_dir) and args.action != 'upload':
        parser.error('Bundle directory options apply only to uploads')
    if args.action == 'submit':
        if args.max_total is None:
            parser.error('Supply the combined, previously displayed quote as --max-total')
        prices = [read(receipts / f'{name}-quote.json')['price']['usd'] for name in args.names
                  if not (receipts / f'{name}-job.json').exists()]
        total = sum(Decimal(str(p)) for p in prices)
        balance = Decimal(str(cli('billing','balance')['balance']['usd']))
        if total > min(balance,args.max_total):
            raise ValueError(f'Unsubmitted jobs cost {total}, live balance {balance}, wave maximum {args.max_total}')

    def action(name):
        command = 'collect' if args.action == 'watch' else args.action
        cmd = [sys.executable, str(Path(__file__).with_name('distil_jobs.py')), '--run-dir', str(run), command, name]
        if args.action == 'upload' and args.quality_dir:
            cmd.extend(['--bundle', str(args.quality_dir / name / 'dataset')])
        elif args.action == 'upload' and args.bundle_dir:
            cmd.extend(['--bundle', str(args.bundle_dir / name)])
        elif args.action == 'quote':
            parent = args.parent or read(receipts / f'{name}-root.json')['id']
            cmd.extend([args.operation,parent])
            if args.config_dir:
                cmd.extend(['--config',str(args.config_dir / (name+'.yaml'))])
        elif command in ('status','collect'):
            cmd.append(OPERATIONS[args.operation][0])
        result = subprocess.run(cmd,capture_output=True)
        if result.returncode:
            return {'name':name,'error':result.stderr.decode('utf-8','replace')[-1200:]}
        receipt = json.loads(result.stdout)
        return {k:receipt[k] for k in ('id','status','job_id','price','balance','sufficient_balance') if k in receipt} | {'name':name}

    with ThreadPoolExecutor(max_workers=4) as pool:
        if args.action == 'watch':
            pending = dict.fromkeys(args.names)
            errors = dict.fromkeys(args.names, 0)
            failed = False
            while pending:
                for row in pool.map(action, list(pending)):
                    name = row['name']
                    state = row.get('status') or row.get('error') or 'Unknown status'
                    if state != pending[name]:
                        print(json.dumps(row), flush=True)
                        pending[name] = state
                    if 'error' in row:
                        errors[name] += 1
                    else:
                        errors[name] = 0
                    if state in {'JOB_SUCCESS','JOB_FAILED','JOB_FAILURE','JOB_CANCELLED','JOB_CANCELED'} or errors[name] == 3:
                        del pending[name]
                        failed |= state != 'JOB_SUCCESS'
                if pending:
                    time.sleep(35)
            return int(failed)
        output = list(pool.map(action,args.names))
    print(json.dumps(output))
    if any('error' in row for row in output):
        return 1
    if args.action=='quote':
        print('Combined USD',sum(Decimal(str(row['price']['usd'])) for row in output))
    return 0


if __name__ == '__main__':
    sys.exit(main())
