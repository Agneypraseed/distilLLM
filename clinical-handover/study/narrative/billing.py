"""Summarize submitted Distil quotes, native terminal evidence, and observed balances."""

import argparse
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path

from distil_jobs import digest, read, write


def usd(value):
    return Decimal(str(value)).quantize(Decimal('0.00000001'))


def summarize(run, opening, closing):
    receipts = run / 'receipts'
    jobs, total = [], Decimal(0)
    for path in receipts.glob('*-job.json'):
        name = path.name.removesuffix('-job.json')
        job = read(path)
        quote_path = receipts / f'{name}-quote.json'
        price = usd(read(quote_path)['price']['usd'])
        total += price
        row = {'label': name, 'operation': job.get('operation'), 'id': job['id'],
               'submitted_utc': job.get('created_at'), 'dry_run_usd': str(price),
               'submission_sha256': digest(path), 'quote_sha256': digest(quote_path)}
        manifest = run / 'downloads' / name / 'export-manifest.json'
        failure = receipts / f'{name}-failure.json'
        if manifest.exists():
            result = read(manifest)
            if result['job_id'] != job['id'] or result['status'] != 'JOB_SUCCESS':
                raise ValueError(f'Mismatched download receipt for {name}')
            row['status'] = result['status']
            row['download_manifest_sha256'] = digest(manifest)
        elif failure.exists():
            row['status'] = 'JOB_FAILURE'
            row['error_log_sha256'] = digest(failure)
        else:
            row['status'] = 'TERMINAL_STATUS_UNCOLLECTED'
        jobs.append(row)
    jobs.sort(key=lambda row: (row['submitted_utc'] or '', row['label']))
    start = usd(read(receipts/f'{opening}-balance.json')['balance']['usd'])
    end = usd(read(receipts/f'{closing}-balance.json')['balance']['usd'])
    return {'currency': 'USD', 'opening_credit': str(start), 'last_observed_credit': str(end),
            'net_credit_draw': str(start-end), 'submitted_quotes_total': str(total),
            'scope': 'Account credit movements include any credits and refunds posted between snapshots. '
                     'Individual values are pre-submission quotations. The quote total does not itemize final charges.',
            'statuses': dict(Counter(row['status'] for row in jobs)), 'jobs': jobs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--opening', default='initial')
    parser.add_argument('--closing', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.run, args.opening, args.closing)
    write(args.out, result)
    print(json.dumps({key: value for key, value in result.items() if key != 'jobs'}))


if __name__ == '__main__':
    main()
