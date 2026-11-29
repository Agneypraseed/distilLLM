"""Measure paired differences in native judge scores at the frozen test-source mix."""

import argparse
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path

import numpy as np

from evaluate import RANKED_STUDENTS, file_sha, read_json, read_rows, write_json


FIRST = 'teacher-first'
REPEAT = 'teacher-repeat'
SEED = 29112026
RESAMPLES = 10000


def matched_scores(details, summary, labels, certified):
    by_case = defaultdict(dict)
    origins = {}
    for row in read_rows(details):
        case, arm, score = row['case_id'], row['arm'], row['distil_score']
        origin = (row['source_type'], row['source_group'], row['numbered_note_sha256'])
        if (arm not in labels or arm in by_case[case] or origins.setdefault(case, origin) != origin
                or type(score) not in (int, float) or not 0 <= score <= 1 or not row['has_export_row']):
            raise ValueError('A paired observation is missing, duplicated or attached to a different source')
        by_case[case][arm] = score
    cases = sorted(by_case)
    sources = [origins[case][0] for case in cases]
    if (len(cases) != summary['test_notes'] or any(set(by_case[c]) != set(labels) for c in cases)
            or len({value[1] for value in origins.values()}) != len(cases)
            or Counter(sources) != summary['test_source_counts']):
        raise ValueError('Expected all frozen case families at the original source counts')
    scores = np.asarray([[by_case[case][arm] for arm in labels] for case in cases])
    for arm, mean in zip(labels, scores.mean(axis=0), strict=True):
        measured_arm = summary['arms'][arm]
        if (not isclose(mean, measured_arm['distil_mean'], abs_tol=1e-12)
                or measured_arm['prediction_export_sha256'] != certified[arm]['sha256']['predictions.jsonl']):
            raise ValueError(f'Rows do not reproduce the archived scores for {arm}')

    return scores, np.asarray(sources)


def score_differences(changes, sources, contrast_names):
    draws = np.zeros((RESAMPLES, changes.shape[1]))
    rng = np.random.Generator(np.random.PCG64(SEED))
    for source in sorted(set(sources)):
        group = changes[sources == source]
        for start in range(0, RESAMPLES, 500):
            stop = min(start + 500, RESAMPLES)
            indexes = rng.integers(0, len(group), size=(stop - start, len(group)))
            draws[start:stop] += group[indexes].sum(axis=1)
    bounds = np.quantile(draws / len(sources), [.025, .975], axis=0, method='linear')
    rows = {}
    for column, arm in enumerate(contrast_names):
        diff = changes[:, column]
        rows[arm] = {'delta_pp': float(diff.mean()), 'interval_95_pp': bounds[:, column].tolist(),
                     'higher': int(sum(diff > 0)), 'lower': int(sum(diff < 0)), 'tied': int(sum(diff == 0))}
    return rows


def intervals(measured, baseline, native=None):
    summary = read_json(measured / 'measure-summary.json')
    teacher = read_json(baseline)
    labels = [FIRST, REPEAT]
    certified = dict(teacher['runs'])
    if native:
        cohort = read_json(native)
        if (cohort['measure_summary_sha256'] != file_sha(measured / 'measure-summary.json')
                or set(cohort['students']) != set(RANKED_STUDENTS)):
            raise ValueError('Student scores do not identify this complete measured cohort')
        labels.extend(RANKED_STUDENTS)
        certified.update(cohort['students'])
    if (set(summary['arms']) != set(labels) or teacher['fixed_blind_arm'] != FIRST
            or teacher['source_lock_sha256'] != summary['lock_sha256']
            or teacher['reference_rows_sha256'] != summary['references_sha256']
            or teacher['metric'] != summary['distil_metric']):
        raise ValueError('Measured candidates, test sources, references or judge metric differ')
    details = measured / 'measure-details.jsonl'
    scores, sources = matched_scores(details, summary, labels, certified)
    rows = score_differences(100 * (scores[:, 1:] - scores[:, :1]), sources, labels[1:])
    return {'metric': summary['distil_metric'], 'comparator': FIRST, 'test_notes': len(sources),
            'sources': summary['test_source_counts'], 'differences': rows, 'resamples': RESAMPLES, 'seed': SEED,
            'method': 'Percentile bootstrap of candidate minus first-teacher judge scores. '
                      'Resample matched case families with replacement within each source at its observed size. '
                      'The same draws apply to every contrast. Intervals reflect case variation within this source '
                      'mix, conditional on these runs and judge. They are marginal 95% intervals.',
            'measure_summary_sha256': file_sha(measured / 'measure-summary.json'),
            'private_details_sha256': file_sha(details), 'teacher_certificate_sha256': file_sha(baseline),
            'native_certificate_sha256': file_sha(native) if native else None}


def scale_intervals(measured, native):
    summary_file = measured / 'measure-summary.json'
    details = measured / 'measure-details.jsonl'
    summary, cohort = read_json(summary_file), read_json(native)
    records = cohort['records']
    labels = sorted(records)
    if (cohort['measure_summary_sha256'] != file_sha(summary_file) or cohort['test_notes'] != 100
            or summary['test_notes'] != 100 or sorted(summary['test_source_counts'].values()) != [25] * 4
            or cohort['source_lock_sha256'] != summary['lock_sha256'] or cohort['references_sha256'] != summary['references_sha256']
            or set(labels) != set(summary['arms']) or len(labels) != 7 or cohort['paired'] != summary['paired']):
        raise ValueError('Expected six matched students and one teacher from the certified fresh evaluation')
    scores, sources = matched_scores(details, summary, labels, records)
    contrasts = [(row['left'], row['right']) for row in cohort['paired']]
    changes = np.column_stack([100 * (scores[:, labels.index(right)] - scores[:, labels.index(left)])
                               for left, right in contrasts])
    effects = score_differences(changes, sources, contrasts)
    comparisons = []
    for pair, original in zip(contrasts, cohort['paired'], strict=True):
        result = effects[pair]
        if not isclose(result['delta_pp'], 100 * original['right_minus_left'], abs_tol=1e-10):
            raise ValueError(f'Paired differences disagree with the certified evaluation for {pair}')
        comparisons.append({'left': pair[0], 'right': pair[1], **result})
    per_source = {source: dict(zip(labels, scores[sources == source].mean(axis=0).tolist(), strict=True))
                  for source in sorted(summary['test_source_counts'])}
    return {'metric': summary['distil_metric'], 'test_notes': len(sources), 'source_counts': summary['test_source_counts'],
            'source_mean_scores': per_source, 'paired_changes': comparisons, 'resamples': RESAMPLES, 'seed': SEED,
            'method': 'Right minus left in percentage points. Resample paired families within each source. '
                      'Marginal 95% percentile intervals reflect case variation conditional on these runs and judge.',
            'native_certificate_sha256': file_sha(native), 'private_details_sha256': file_sha(details)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--measure', type=Path, required=True)
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument('--teacher-baseline', type=Path)
    phase.add_argument('--scaled-native', type=Path, help='Six finalists and High teacher on the fresh 100 notes')
    parser.add_argument('--native', type=Path, help='Include the four tuned arms from verified native-scores.json')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.scaled_native and args.native:
        parser.error('--native accompanies the initial --teacher-baseline comparison')
    result = (scale_intervals(args.measure, args.scaled_native) if args.scaled_native
              else intervals(args.measure, args.teacher_baseline, args.native))
    write_json(args.out, result)
