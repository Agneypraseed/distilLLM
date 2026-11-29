"""Freeze identical held-out inputs and nested 3k, 7k and 10k training prefixes for two finalists."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from attribution import unsupported_patient_attribution

NARRATIVE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(NARRATIVE))
from cloud_inputs import STUDENTS, config, write_text
from cohort import cloud_bundle
from distil_jobs import DEFAULT_RUN, digest, read, write
from evaluation.evaluate import admissible, load_cases, messages, read_rows, structural, user_message, verify_inputs, write_rows
from label_gate import MODEL, material


def keyed_targets(path):
    results = {}
    for row in read_rows(path):
        source, target = user_message(messages(row, 'messages'))
        if not target or source in results:
            raise ValueError(f'{path}: expected unique labeled notes')
        results[source] = row
    return results


def reviewed_batch(run, name):
    scale = run / 'scaling'
    checked = scale / 'checked' / 'labels' / name
    mechanical = checked / 'accepted.jsonl'
    candidate_stamp = read(checked / 'inputs-lock.json')
    if candidate_stamp['outputs']['accepted.jsonl'] != digest(mechanical):
        raise ValueError(f'{name}: candidate labels differ from original screening')
    source = scale / 'partitions' / name / 'manifest.jsonl'
    if not source.is_file():
        source = run / 'reserve-activation' / 'partitions' / name / 'manifest.jsonl'
    if digest(source) != candidate_stamp['inputs']['source']:
        raise ValueError(f'{name}: the source batch differs from original screening')
    case_keys = {case.numbered for case in load_cases(source, 'train')}
    decisions = dict.fromkeys(case_keys, 'mechanical_failure')
    if not mechanical.stat().st_size:
        return decisions, {}
    gate = scale / 'checked' / 'reconciled' / ('gate-' + name)
    summary = read(gate / 'summary.json')
    stamp = read(gate / 'inputs-lock.json')
    approved_file = gate / 'accepted.jsonl'
    ledger = gate / 'decisions.jsonl'
    if (stamp['outputs']['accepted.jsonl'] != digest(approved_file) or summary['model'] != MODEL
            or stamp['outputs']['decisions.jsonl'] != digest(ledger)
            or summary['input_sha256'] != digest(mechanical)):
        raise ValueError(f'{name}: independent source reviews do not bind these labels')
    approved = keyed_targets(approved_file)
    originals = keyed_targets(mechanical)
    prompts, _ = material(originals.values())
    verdicts = read_rows(ledger)
    if len(verdicts) != len(prompts) or {row['review_id'] for row in verdicts} != set(prompts):
        raise ValueError(f'{name}: factual review ledger does not cover the screened candidates')
    for row in verdicts:
        source_note = prompts[row['review_id']]['numbered_note']
        if source_note not in decisions:
            raise ValueError(f'{name}: factual review source does not belong to the batch')
        decisions[source_note] = row['verdict']
    if (len(approved) != summary['counts'].get('accept', 0)
            or any(originals.get(note) != row for note, row in approved.items())):
        raise ValueError(f'{name}: approved labels differ from the reviewed subset')
    if {note for note, state in decisions.items() if state == 'accept'} != set(approved):
        raise ValueError(f'{name}: factual verdicts disagree with the approved subset')
    return decisions, approved


def extend(run, ordered_manifest, size, original):
    scale = run / 'scaling'
    bank = read(scale / 'bank-summary.json')
    verified = read(scale / 'bank-verification.json')
    order_sha = digest(ordered_manifest)
    if (bank['expansion_order_sha256'] != order_sha or verified['expansion_order_sha256'] != order_sha
            or verified['candidate_rows'] != bank['study_candidate_rows']
            or verified['exact_near_or_family_overlap'] or not verified['no_repeated_numbered_note']
            or verified['fresh_exclusion_sha256'] != digest(scale / 'holdout/exclusions.jsonl')
            or verified['baseline_train_sha256'] != digest(run / 'cohort/train.jsonl')):
        raise ValueError('The ordered expansion does not match the independently checked source bank')
    cases = load_cases(ordered_manifest, 'train')
    metadata = read_rows(ordered_manifest)
    carry_dir = scale / 'approved-carry'
    carry = keyed_targets(carry_dir / 'train.jsonl')
    carried_sources = load_cases(carry_dir / 'manifest.jsonl', 'train')
    reserve = read(scale / 'reserve-summary.json')
    if (digest(carry_dir / 'train.jsonl') != reserve['carried_train_sha256']
            or list(carry) != [case.numbered for case in carried_sources]
            or [case.numbered for case in cases[:len(carry)]] != list(carry)):
        raise ValueError('The ordered expansion must start with the frozen, unused approvals')
    selected, rows, batches = [], [], {}
    counts = Counter()
    by_source = {}
    seen = set(original)
    for index, (case, meta) in enumerate(zip(cases, metadata, strict=True), start=1):
        if case.numbered in seen:
            raise ValueError(f'Repeated training note at expansion position {index}')
        seen.add(case.numbered)
        if index <= len(carry):
            row = carry[case.numbered]
            disposition = 'carried_approval'
        else:
            batch = meta['scale_label_batch']
            if batch not in batches:
                batches[batch] = reviewed_batch(run, batch)
            decisions, approved = batches[batch]
            if case.numbered not in decisions:
                raise ValueError(f'Expansion position {index} does not belong to its screened batch')
            row = approved.get(case.numbered)
            disposition = decisions[case.numbered]
        if row is not None:
            _, target = user_message(messages(row, 'messages'))
            if not admissible(structural(target, case.spans)):
                raise ValueError(f'Accepted expansion position {index} fails the production check')
            if unsupported_patient_attribution(case.note, target):
                disposition = 'patient_attribution_hold'
                row = None
        counts[disposition] += 1
        by_source.setdefault(case.source_type, Counter())[disposition] += 1
        if row is None:
            continue
        rows.append(row)
        selected.append(case)
        if len(rows) == size:
            return rows, selected, {'candidates_considered': index, 'dispositions': dict(counts),
                                    'by_source': {src: dict(group) for src, group in sorted(by_source.items())}}
    raise ValueError(f'Only {len(rows)} additional targets passed; this cohort needs {size}')


def freeze(args):
    run = args.run
    base = run / 'cohort'
    original_file = base / 'train.jsonl'
    original = keyed_targets(original_file)
    proof = read(base / 'summary.json')
    old_sources = run / 'reserve-activation' / 'manifest.jsonl'
    if (len(original) != 3000 or digest(original_file) != proof['dataset_sha256']['train.jsonl']
            or digest(original_file) != digest(run / 'downloads' / 'narrative-3000' / 'train.jsonl')
            or digest(old_sources) != proof['train_manifest_sha256']):
        raise ValueError('The first 3,000 pairs differ from the shared native training upload')
    original_cases = {c.numbered: c for c in load_cases(old_sources, 'train')}
    selected = [original_cases[note] for note in original]
    expansion = {'candidates_considered': 0, 'dispositions': {}, 'by_source': {}}
    additions = []
    if args.size > len(original):
        if args.order is None:
            raise ValueError('Expected a frozen, ordered training expansion manifest')
        additions, new_cases, expansion = extend(run, args.order, args.size - len(original), original)
        selected += new_cases
    fresh_cases = load_cases(args.test_manifest, 'test')
    if digest(args.test_manifest) != digest(run / 'scaling' / 'holdout' / 'manifest.jsonl'):
        raise ValueError('The evaluation manifest differs from the separately locked fresh holdout')
    verify_inputs(fresh_cases, run / 'scaling' / 'holdout' / 'inputs.jsonl')
    certificate_path = run / 'scaling/holdout/reference-final/summary.json'
    certificate = read(certificate_path)
    if (certificate['reference_sha256'] != digest(args.references) or certificate['locked'] != 100
            or certificate['ready'] != 100 or certificate['pending'] != 0):
        raise ValueError('References differ from the completed independent source-fidelity review')
    refs = verify_inputs(fresh_cases, args.references, reference_required=True)
    if len(fresh_cases) != 100 or any(not admissible(structural(target, case.spans)) for case, target in refs.values()):
        raise ValueError('Expected 100 admissible references in frozen source order')
    protected = [run / 'inputs/test/manifest.jsonl', run / 'inputs/development/manifest.jsonl',
                 run / 'sources/frontier-external/panel/manifest.jsonl', args.test_manifest]
    protected_rows = [row for path in protected for row in read_rows(path)]
    if len({case.case_id for case in selected}) != len(selected):
        raise ValueError('One source case occurs more than once in the training selection')
    for field in ('case_id', 'source_group', 'numbered_note_sha256'):
        train_keys = {c.metadata()[field] for c in selected}
        if train_keys.intersection(row[field] for row in protected_rows):
            raise ValueError(f'A training example shares a protected {field}')
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as temporary:
        stage = Path(temporary) / 'frozen'
        stage.mkdir()
        training = stage / 'train.jsonl'
        shutil.copyfile(original_file, training)
        if additions:
            append_file = stage / 'additions.jsonl'
            write_rows(append_file, additions)
            with training.open('ab') as target, append_file.open('rb') as source:
                shutil.copyfileobj(source, target)
            append_file.unlink()
        if args.size == 10000 and not args.prefix:
            raise ValueError('Verify the actual 7,000-row file before freezing 10,000')
        prefix = (args.prefix / 'dataset' / 'train.jsonl') if args.prefix else original_file
        prefix_data = prefix.read_bytes()
        if ((args.size == 10000 and len(prefix_data.splitlines()) != 7000)
                or not training.read_bytes().startswith(prefix_data) or len(read_rows(training)) != args.size):
            raise ValueError('Training is not a byte-identical extension of the preceding cohort')
        dataset = cloud_bundle(stage / 'dataset', train=training, test=args.references)
        (stage / 'configs').mkdir()
        models = {}
        for model in args.students or ():
            name = f'scale-{args.size}-{model.lower().replace(".", "p")}'
            path = stage / 'configs' / (name + '.yaml')
            write_text(path, config(model))
            models[name] = {'model': model, 'config_sha256': digest(path)}
        write(stage / 'summary.json', {
            'purpose': 'matched_student_cohort' if models else 'dataset_staging_before_student_selection',
            'train_rows': len(selected), 'train_families': len({c.source_group for c in selected}),
            'train_sources': dict(Counter(c.source_type for c in selected)),
            'fresh_notes': len(fresh_cases), 'fresh_test_source_sha256': digest(args.test_manifest),
            'reference_review_certificate_sha256': digest(certificate_path),
            'protected_manifest_sha256': [digest(p) for p in protected],
            'dataset_sha256': dataset, 'prefix_train_sha256': digest(prefix), 'students': models,
            'expansion_order_sha256': digest(args.order) if args.size > 3000 else None,
            'added_target_attribution_check_sha256': digest(Path(__file__).with_name('attribution.py'))
            if args.size > 3000 else None,
            'last_expansion_position_considered': expansion['candidates_considered'],
            'expansion_review_counts': expansion})
        stage.rename(args.out)
    return read(args.out / 'summary.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--order', type=Path)
    parser.add_argument('--size', type=int, choices=[3000, 7000, 10000], required=True)
    parser.add_argument('--prefix', type=Path, help='Previously frozen cohort directory')
    parser.add_argument('--test-manifest', type=Path, required=True)
    parser.add_argument('--references', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--students', nargs=2, choices=STUDENTS)
    mode.add_argument('--data-only', action='store_true', help='Stage the verified native dataset before selecting finalists')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.students and len(set(args.students)) != 2:
        parser.error('Pass the two different finalists')
    print(json.dumps(freeze(args)))
