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

    by_case = defaultdict(dict)
    origins = {}
    details = measured / 'measure-details.jsonl'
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

    changes = 100 * (scores[:, 1:] - scores[:, :1])
    draws = np.zeros((RESAMPLES, changes.shape[1]))
    rng = np.random.Generator(np.random.PCG64(SEED))
    for source in sorted(set(sources)):
        group = changes[np.asarray(sources) == source]
        for start in range(0, RESAMPLES, 500):
            stop = min(start + 500, RESAMPLES)
            indexes = rng.integers(0, len(group), size=(stop - start, len(group)))
            draws[start:stop] += group[indexes].sum(axis=1)
    bounds = np.quantile(draws / len(cases), [.025, .975], axis=0, method='linear')
    rows = {}
    for column, arm in enumerate(labels[1:]):
        diff = changes[:, column]
        rows[arm] = {'delta_pp': float(diff.mean()), 'interval_95_pp': bounds[:, column].tolist(),
                     'higher': int(sum(diff > 0)), 'lower': int(sum(diff < 0)), 'tied': int(sum(diff == 0))}
    return {'metric': summary['distil_metric'], 'comparator': FIRST, 'test_notes': len(cases),
            'sources': summary['test_source_counts'], 'differences': rows, 'resamples': RESAMPLES, 'seed': SEED,
            'method': 'Percentile bootstrap of candidate minus first-teacher judge scores. '
                      'Resample matched case families with replacement within each source at its observed size. '
                      'The same draws apply to every contrast. Intervals reflect case variation within this source '
                      'mix, conditional on these runs and judge. They are marginal 95% intervals.',
            'measure_summary_sha256': file_sha(measured / 'measure-summary.json'),
            'private_details_sha256': file_sha(details), 'teacher_certificate_sha256': file_sha(baseline),
            'native_certificate_sha256': file_sha(native) if native else None}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--measure', type=Path, required=True)
    parser.add_argument('--teacher-baseline', type=Path, required=True)
    parser.add_argument('--native', type=Path, help='Include the four tuned arms from verified native-scores.json')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    write_json(args.out, intervals(args.measure, args.teacher_baseline, args.native))
