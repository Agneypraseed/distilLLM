"""Freeze matched student inputs or prepare a second teacher pass on unaccepted notes."""

import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from cloud_inputs import STUDENTS, build, config, write_text
from distil_jobs import identity
from label_gate import MODEL
from evaluation.evaluate import admissible, compact, file_sha, load_cases, messages, read_json, read_rows
from evaluation.evaluate import structural, user_message, verify_inputs, write_json, write_rows


def pair(note, label=None):
    turns = [{'role': 'user', 'content': note}]
    if label is not None:
        turns.append({'role': 'assistant', 'content': label})
    return {'messages': turns}


def approved_rows(cases, gates):
    known = {case.numbered: case for case in cases}
    approved, source_gate = {}, {}
    receipts = []
    for gate in gates:
        summary_path = gate / 'summary.json'
        summary = read_json(summary_path)
        rows_path = gate / 'accepted.jsonl'
        rows = read_rows(rows_path)
        if summary['model'] != MODEL or len(rows) != summary['counts'].get('accept', 0):
            raise ValueError(f'{gate}: review source or accepted count differs')
        for row in rows:
            note, label = user_message(messages(row, 'messages'))
            if note not in known or note in approved or not label:
                raise ValueError(f'{gate}: repeated or unknown label')
            if not admissible(structural(label, known[note].spans)):
                raise ValueError(f'{gate}: previously accepted label does not pass the app checks')
            approved[note] = label
            source_gate[note] = gate.name
        receipts.append({'gate': gate.name, 'accepted': len(rows), 'rows_sha256': file_sha(rows_path),
                         'summary_sha256': file_sha(summary_path)})
    return approved, source_gate, receipts


def cloud_bundle(output, *, traces=None, train=None, test=None):
    return build(SimpleNamespace(output=output, student=STUDENTS[-1], split='train',
                                 traces=traces, teacher_inputs=None, train=train, test=test))


def make_batches(stage, ordered, manifest, batch_size, prefix):
    if batch_size < 1:
        raise ValueError('Batch size must be positive')
    by_id = {row['case_id']: row for row in manifest}
    names = []
    for start in range(0, len(ordered), batch_size):
        name = f'{prefix}-{start // batch_size + 1:02d}'
        group = ordered[start:start + batch_size]
        folder = stage / 'partitions' / name
        write_rows(folder / 'inputs.jsonl', [pair(case.numbered) for case in group])
        write_rows(folder / 'manifest.jsonl', [by_id[case.case_id] for case in group])
        cloud_bundle(stage / 'bundles' / name, traces=folder / 'inputs.jsonl')
        names.append({'name': name, 'inputs': len(group), 'input_sha256': file_sha(folder / 'inputs.jsonl')})
    return {'batches': names}


def use_reserve(args, stage, primary):
    available = read_rows(args.reserve_manifest)
    if not 1 <= args.count <= len(available):
        raise ValueError('Reserve count is outside the frozen pool')
    if any(row.get('split') != 'train_reserve' for row in available):
        raise ValueError('Expected a frozen training reserve manifest')
    extras = [dict(row, split='train') for row in available[:args.count]]
    all_rows = read_rows(args.manifest) + extras
    total = len(all_rows)
    for field in ('case_id', 'source_group', 'numbered_note_sha256'):
        if len({row[field] for row in all_rows}) != total:
            raise ValueError(f'Duplicate {field} in expanded training pool')
    path = stage/'manifest.jsonl'
    write_rows(path, all_rows)
    cases = load_cases(path, 'train')[len(primary):]
    batches = make_batches(stage, cases, extras, args.batch_size, args.prefix)
    return {'primary_candidates': len(primary), 'reserve_candidates': len(extras),
            'reserve_source_sha256': file_sha(args.reserve_manifest), 'expanded_manifest_sha256': file_sha(path),
            'reserve_sources': dict(Counter(case.source_type for case in cases)), **batches}


def freeze(args, stage, cases, approved, source_gate):
    target = len(cases) if args.target is None else args.target
    minimum = target if args.minimum is None else args.minimum
    if not 1 <= minimum <= target <= len(cases) or len(approved) < minimum:
        raise ValueError(f'Only {len(approved)}/{len(cases)} training cases passed, minimum {minimum}.')
    selected = [case for case in cases if case.numbered in approved][:target]
    training = [pair(case.numbered, approved[case.numbered]) for case in selected]
    test_cases = load_cases(args.test_manifest, 'test')
    references = verify_inputs(test_cases, args.references, reference_required=True)
    families = {case.source_group for case in cases}
    if families.intersection(case.source_group for case in test_cases):
        raise ValueError('Test family is in the training pool')
    for case, label in references.values():
        if not admissible(structural(label, case.spans)):
            raise ValueError(f'{case.case_id}: evaluation reference fails the published structural check')
    write_rows(stage / 'train.jsonl', training)
    write_rows(stage / 'test.jsonl', [pair(case.numbered, label) for case, label in references.values()])
    bundle = cloud_bundle(stage / 'dataset', train=stage / 'train.jsonl', test=stage / 'test.jsonl')
    configs = stage / 'configs'
    configs.mkdir()
    model_files = {}
    for student in STUDENTS:
        name = student.lower().replace('.', 'p')
        path = configs / f'{name}.yaml'
        write_text(path, config(student))
        model_files[name] = {'model': student, 'config_sha256': file_sha(path)}
    return {'student_training_rows': len(training), 'test_cases': len(test_cases),
            'test_manifest_sha256': file_sha(args.test_manifest),
            'references_sha256': file_sha(args.references), 'dataset_sha256': bundle, 'students': model_files,
            'training_by_source': dict(Counter(case.source_type for case in selected)),
            'training_by_approval_batch': dict(Counter(source_gate[case.numbered] for case in selected)),
            'training_by_prior_exposure': dict(Counter(case.previous_exposure for case in selected))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parsers = parser.add_subparsers(dest='action', required=True)
    for action in ('remaining', 'freeze', 'reserve'):
        sub = parsers.add_parser(action)
        sub.add_argument('--manifest', type=Path, required=True)
        if action != 'reserve':
            sub.add_argument('--gates', type=Path, nargs='+', required=True)
        sub.add_argument('--out', type=Path, required=True)
        if action in ('remaining', 'reserve'):
            sub.add_argument('--prefix', type=identity, default='reserve' if action == 'reserve' else 'second-pass')
            sub.add_argument('--batch-size', type=int, default=384)
            if action == 'reserve':
                sub.add_argument('--reserve-manifest', type=Path, required=True)
                sub.add_argument('--count', type=int, required=True)
        else:
            sub.add_argument('--test-manifest', type=Path, required=True)
            sub.add_argument('--references', type=Path, required=True)
            sub.add_argument('--minimum', type=int, help='Document a smaller validated dataset explicitly')
            sub.add_argument('--target', type=int, help='Keep the earliest accepted families in the frozen source order')
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    cases = load_cases(args.manifest, 'train')
    summary = {'training_pool': len(cases), 'train_manifest_sha256': file_sha(args.manifest)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as temporary:
        stage = Path(temporary) / 'stage'
        stage.mkdir()
        if args.action == 'reserve':
            extra = use_reserve(args, stage, cases)
        else:
            approved, source_gate, gates = approved_rows(cases, args.gates)
            missing = [case for case in cases if case.numbered not in approved]
            summary.update(approved=len(approved), unaccepted=len(missing), independent_gates=gates)
            extra = (make_batches(stage, missing, read_rows(args.manifest), args.batch_size, args.prefix)
                     if args.action == 'remaining' else freeze(args, stage, cases, approved, source_gate))
        write_json(stage / 'summary.json', summary | extra)
        stage.rename(args.out)
    print(compact(summary | extra))


if __name__ == '__main__':
    main()
