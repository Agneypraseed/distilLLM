"""Summarize submitted Distil quotes, native terminal evidence, and observed balances."""

import argparse
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path

from distil_jobs import digest, read, write


def usd(value):
    return Decimal(str(value)).quantize(Decimal('0.00000001'))


def stage(name, operation):
    if operation == 'student':
        return 'Student training and native evaluation'
    if name.startswith('amie-'):
        return 'Google AMIE transfer evaluation'
    if name.startswith(('inventory', 'primary-grade', 'scale-inventory', 'scale-grade')):
        return 'Independent primary audit'
    if name.startswith(('teacher-', 'scale-teacher')):
        return 'Teacher baseline and repeat'
    if name.endswith('-refs') or name.startswith(('reference-', 'scale-fresh-reference', 'scale-reference-')):
        return 'Development and test references'
    if name.startswith('gate-'):
        return 'Training target quality review'
    if name.startswith(('train-smoke', 'mixed-preview', 'production-', 'fixed-production-', 'revised-', 'reserve-',
                        'scale-label-', 'scale-revised-')):
        return 'Training target generation and revision'
    raise ValueError(f'Unclassified study submission: {name}')


def summarize(run, opening, closing):
    receipts = run / 'receipts'
    jobs, total = [], Decimal(0)
    for path in receipts.glob('*-job.json'):
        name = path.name.removesuffix('-job.json')
        job = read(path)
        quote_path = receipts / f'{name}-quote.json'
        price = usd(read(quote_path)['price']['usd'])
        total += price
        request = receipts / f'{name}-request.json'
        operation = read(request)['operation'] if request.is_file() else job['operation']
        row = {'label': name, 'operation': operation, 'stage': stage(name, operation), 'id': job['id'],
               'submitted_utc': job.get('created_at'), 'dry_run_usd': str(price),
               'submission_sha256': digest(path), 'quote_sha256': digest(quote_path)}
        manifest = run / 'downloads' / name / 'export-manifest.json'
        failure = receipts / f'{name}-failure.json'
        terminal = receipts / f'{name}-terminal.json'
        if manifest.exists():
            result = read(manifest)
            if result['job_id'] != job['id'] or result['status'] != 'JOB_SUCCESS':
                raise ValueError(f'Mismatched download receipt for {name}')
            row['status'] = result['status']
            row['download_manifest_sha256'] = digest(manifest)
        elif terminal.exists():
            state = read(terminal)
            if state['job_id'] != job['id'] or state['status'] not in {'JOB_FAILURE','JOB_FAILED','JOB_CANCELLED','JOB_CANCELED'}:
                raise ValueError(f'Mismatched terminal receipt for {name}')
            row['status'] = state['status']
            row['terminal_receipt_sha256'] = digest(terminal)
            if failure.exists():
                row['error_log_sha256'] = digest(failure)
        elif failure.exists():
            row['status'] = 'JOB_FAILURE'
            row['error_log_sha256'] = digest(failure)
        else:
            row['status'] = 'TERMINAL_STATUS_UNCOLLECTED'
        jobs.append(row)
    jobs.sort(key=lambda row: (row['submitted_utc'] or '', row['label']))
    start = usd(read(receipts/f'{opening}-balance.json')['balance']['usd'])
    end = usd(read(receipts/f'{closing}-balance.json')['balance']['usd'])
    grouped = {}
    for label in dict.fromkeys(row['stage'] for row in jobs):
        members = [row for row in jobs if row['stage'] == label]
        grouped[label] = {'jobs': len(members), 'statuses': dict(Counter(row['status'] for row in members)),
                          'submitted_quotes_usd': str(sum(usd(row['dry_run_usd']) for row in members))}
    result = {'currency': 'USD', 'opening_credit': str(start), 'last_observed_credit': str(end),
            'net_credit_draw': str(start-end), 'submitted_quotes_total': str(total),
            'opening_receipt_sha256': digest(receipts / f'{opening}-balance.json'),
            'closing_receipt_sha256': digest(receipts / f'{closing}-balance.json'),
            'scope': 'Stage totals sum pre-submission quotes, including failed jobs. '
                     'Balance snapshots measure net account activity, including credits and refunds. '
                     'Final itemized charges per job were unavailable in these receipts.',
            'statuses': dict(Counter(row['status'] for row in jobs)), 'stages': grouped, 'jobs': jobs}
    before = receipts / 'student-before-balance.json'
    after = receipts / 'student-after-submission-balance.json'
    if before.is_file() and after.is_file():
        first = usd(read(before)['balance']['usd'])
        last = usd(read(after)['balance']['usd'])
        result['student_submission_credit_window'] = {
            'before': str(first), 'after': str(last), 'observed_credit_draw': str(first - last),
            'before_receipt_sha256': digest(before), 'after_receipt_sha256': digest(after)}
    refunds_file = receipts / 'posted-refunds.json'
    if refunds_file.is_file():
        observation = read(refunds_file)
        by_id = {row['id']: row for row in jobs}
        for refund in observation['refunds']:
            job = by_id[refund['job_id']]
            if (job['status'] != 'JOB_FAILURE'
                    or abs(usd(refund['displayed_usd']) - usd(job['dry_run_usd'])) >= Decimal('.01')):
                raise ValueError(f'Posted refund differs from the failed job quote for {job["label"]}')
        result['posted_refunds'] = observation
        result['refund_observation_sha256'] = digest(refunds_file)
    return result


def plot_costs(ledger, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter

    stages = sorted(ledger['stages'].items(), key=lambda item: usd(item[1]['submitted_quotes_usd']), reverse=True)
    costs = [usd(row['submitted_quotes_usd']) for _, row in stages]
    if not costs or sum(costs) != usd(ledger['submitted_quotes_total']):
        raise ValueError('Stage costs must sum to all submitted prices')
    with plt.rc_context({'svg.hashsalt': 'narrative-cost-by-stage', 'svg.fonttype': 'none',
                         'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10}):
        fig, ax = plt.subplots(figsize=(9, .48 * len(stages) + 1.9), layout='constrained')
        labels = [label for label, _ in stages]
        bars = ax.barh(labels, [float(value) for value in costs],
                       color=['#00756d' if label.startswith('Student training') else '#184969' for label in labels])
        ax.invert_yaxis()
        amounts = [f'${cost:.2f}  ({row["jobs"]} {"job" if row["jobs"] == 1 else "jobs"})'
                   for cost, (_, row) in zip(costs, stages, strict=True)]
        ax.bar_label(bars, labels=amounts, padding=5, fontsize=9.5)
        ax.set_xlim(0, float(max(costs)) * 1.32)
        ax.set_xlabel('Sum of submitted dry-run quotes (USD)')
        ax.set_title('What Distil quoted for each stage', loc='left', weight='bold')
        ax.xaxis.set_major_formatter(StrMethodFormatter('${x:,.0f}'))
        ax.grid(axis='x', color='#e2e8e8')
        ax.set_axisbelow(True)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, format='svg', metadata={'Date': None, 'Title': ax.get_title(),
                    'Description': 'Includes the dry-run price for each submitted job, including failures. '
                                   'The associated JSON provides observed prepaid balances.'})
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', nargs='?', type=Path)
    parser.add_argument('--opening', default='initial')
    parser.add_argument('--closing')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--from-ledger', type=Path, help='Replot an existing public aggregate JSON')
    parser.add_argument('--plot', type=Path, help='Write an SVG of submitted quote totals by stage')
    args = parser.parse_args()
    if args.from_ledger:
        if args.run or args.closing or args.out or not args.plot:
            parser.error('Use --from-ledger with --plot to reproduce a figure')
        result = read(args.from_ledger)
    else:
        if not (args.run and args.closing and args.out):
            parser.error('Supply the private run directory, --closing and --out')
        result = summarize(args.run, args.opening, args.closing)
        write(args.out, result)
    if args.plot:
        plot_costs(result, args.plot)
    print(json.dumps({key: value for key, value in result.items() if key != 'jobs'}))


if __name__ == '__main__':
    main()
