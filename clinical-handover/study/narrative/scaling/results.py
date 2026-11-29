"""Compare the two prespecified finalists on the same fresh notes at three training sizes."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

NARRATIVE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(NARRATIVE), str(NARRATIVE / 'evaluation')]
from cloud_inputs import HIGH, STUDENTS
from distil_jobs import DEFAULT_RUN, digest, read, write
from evaluate import DISTIL_METRICS, compact, config_fields, load_cases, measure, messages, open_lock, read_rows, user_message
from figures import native_arm


SIZES = (3000, 7000, 10000)
TEACHER = 'scale-teacher'


def finalists(primary):
    review = read(primary)
    decision = review['student_selection']
    order = decision['ranking']
    if (review['source_notes'] != 60 or review['test_notes'] != 200 or set(order or ()) != set(STUDENTS)
            or len(order) != len(STUDENTS) or decision['missing_students'] or decision['unresolved_students']
            or not review['native_grading_archives']):
        raise ValueError('The original four-way source audit must identify both qualified finalists')
    return order[:2]


def tag(model, size):
    return f'scale-{size}-' + model.lower().replace('.', 'p')


def validate_upload(run, name, root, files):
    receipt = read(run / 'receipts' / (name + '-root.json'))
    if (receipt['operation'] != 'direct_upload' or receipt['status'] != 'JOB_SUCCESS'
            or read(run / 'receipts' / (name + '-inputs.json')) != files):
        raise ValueError(f'{name}: the native upload differs from the frozen dataset')
    for filename, expected in files.items():
        if digest(root / filename) != expected:
            raise ValueError(f'{name}: different staged {filename}')
    return receipt['id']


def native_prefix(run, size, stage, dataset, previous):
    name = f'scale-{size}'
    frozen_id = validate_upload(run, name, stage / 'dataset', dataset)
    directory = run / 'downloads' / name
    info = read(directory / 'export-manifest.json')
    train = (directory / 'train.jsonl').read_bytes()
    if (info['job_id'] != frozen_id or info['kind'] != 'dataset' or info['status'] != 'JOB_SUCCESS'
            or any(info['files'].get(key) != sha or digest(directory / key) != sha for key, sha in dataset.items())
            or len(train.splitlines()) != size or not train.startswith(previous)
            or size == SIZES[0] and train != (run / 'cohort/train.jsonl').read_bytes()):
        raise ValueError(f'{size}: native dataset bytes differ from the frozen files or preceding prefix')
    return frozen_id, train


def dataset_report(run, out):
    scale = run / 'scaling'
    manifests = [run / 'reserve-activation/manifest.jsonl', scale / 'expansion-order.jsonl']
    origin = {}
    for path in manifests:
        for case in load_cases(path, 'train'):
            entry = (case.case_id, case.source_group, case.source_type)
            if origin.setdefault(case.numbered, entry) != entry:
                raise ValueError('A numbered training note has conflicting source lineage')
    fresh = load_cases(scale / 'holdout/manifest.jsonl', 'test')
    protected = {case.source_group for case in fresh}
    test_sha = digest(scale / 'holdout/reference-final/test.jsonl')
    previous = b''
    cohorts = []
    for size in SIZES:
        stage = scale / 'preupload' / str(size)
        proof = read(stage / 'summary.json')
        dataset = proof['dataset_sha256']
        parent, previous = native_prefix(run, size, stage, dataset, previous)
        archive = run / 'downloads' / f'scale-{size}'
        cases = []
        for row in read_rows(archive / 'train.jsonl'):
            note, target = user_message(messages(row, 'messages'))
            if not target or note not in origin:
                raise ValueError(f'{size}: missing target or source lineage')
            cases.append(origin[note])
        groups = Counter(case[1] for case in cases)
        sources = Counter(case[2] for case in cases)
        added = proof['expansion_review_counts']
        dispositions = added['dispositions']
        if (len({case[0] for case in cases}) != size or protected.intersection(groups) or max(groups.values()) > 3
                or test_sha != dataset['test.jsonl'] or len(groups) != proof['train_families'] or sources != proof['train_sources']
                or sum(dispositions.values()) != added['candidates_considered']
                or dispositions.get('accept', 0) + dispositions.get('carried_approval', 0) != size - SIZES[0]):
            raise ValueError(f'{size}: counts, eligibility, families or holdout differ from the frozen dataset')
        cohorts.append({'training_rows':size, 'families':len(groups), 'training_sources':dict(sorted(sources.items())),
                        'max_encounters_per_family':max(groups.values()), 'dataset_id':parent,
                        'training_file_sha256':dataset['train.jsonl'], 'additional_training_screen':added,
                        'native_download_manifest_sha256':digest(archive / 'export-manifest.json')})
    write(out, {'training_cohorts':cohorts, 'fresh_test_notes':len(fresh), 'fresh_test_file_sha256':test_sha,
                'fresh_test_sources':dict(sorted(Counter(case.source_type for case in fresh).items())),
                'candidate_source_manifest_sha256':[digest(path) for path in manifests], 'byte_nested':True})


def certify(run, primary, out):
    selected = finalists(primary)
    holdout = run / 'scaling/holdout'
    lock = holdout / 'blind-lock/lock.json'
    manifest = holdout / 'manifest.jsonl'
    inputs = holdout / 'inputs.jsonl'
    references = holdout / 'reference-final/test.jsonl'
    cert = holdout / 'reference-final/summary.json'
    cases, sampled, _ = open_lock(lock, manifest, inputs)
    if (len(cases), len(sampled), read(cert)['reference_sha256']) != (100, 60, digest(references)):
        raise ValueError('Expected the independently checked, frozen 100-note fresh benchmark')
    spec = {}
    previous = b''
    for size in SIZES:
        stage = run / 'scaling/frozen' / str(size)
        cohort = read(stage / 'summary.json')
        dataset = cohort['dataset_sha256']
        frozen_id, previous = native_prefix(run, size, stage, dataset, previous)
        arm_names = [tag(model, size) for model in selected]
        if (cohort['train_rows'] != size or cohort['reference_review_certificate_sha256'] != digest(cert)
                or set(cohort['students']) != set(arm_names) or dataset['test.jsonl'] != digest(references)):
            raise ValueError(f'{size}: wrong finalist architectures, training size or references')
        for name, model in zip(arm_names, selected, strict=True):
            requested = stage / 'configs' / (name + '.yaml')
            if cohort['students'][name] != {'model': model, 'config_sha256': digest(requested)}:
                raise ValueError(f'{name}: architecture or requested configuration changed')
            spec[name] = (model, size, frozen_id, requested, dataset['train.jsonl'])
    teacher_root = read(run / 'receipts' / (TEACHER + '-root.json'))
    teacher_input = read(run / 'receipts' / (TEACHER + '-inputs.json'))
    if (teacher_input['test.jsonl'] != digest(references) or teacher_root['operation'] != 'direct_upload'
            or teacher_root['status'] != 'JOB_SUCCESS'):
        raise ValueError('Teacher baseline did not receive the common checked reference file')
    spec[TEACHER] = (HIGH, None, teacher_root['id'], None, None)
    names = list(spec)
    pairs = [f'{TEACHER}={name}' for name in names if name != TEACHER]
    for model in selected:
        for smaller, larger in ((3000, 7000), (7000, 10000), (3000, 10000)):
            pairs.append(f'{tag(model, smaller)}={tag(model, larger)}')
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temporary:
        stage = Path(temporary) / 'results'
        measure(SimpleNamespace(lock=lock, manifest=manifest, inputs=inputs, references=references, out=stage,
                                arm=[f"{name}={run / 'downloads' / name / 'predictions.jsonl'}" for name in names],
                                metric=DISTIL_METRICS[0], compare=pairs))
        summary = read(stage / 'measure-summary.json')
        records, settings = {}, set()
        for name, (model, size, dataset_id, requested, train_sha) in spec.items():
            directory = run / 'downloads' / name
            arm = summary['arms'][name]
            if arm['distil_score_rows'] != 100:
                raise ValueError(f'{name}: incomplete native judge evaluations on the fresh 100')
            operation = 'student' if size else 'teacher'
            row = (native_arm(directory, arm, 'slm', DISTIL_METRICS[0], 'tuned_model_performance',
                              'base_model_performance', student=model) if size
                   else native_arm(directory, arm, 'teacher-evaluation', DISTIL_METRICS[0], 'teacher_performance'))
            receipts = run / 'receipts'
            request = read(receipts / f'{name}-request.json')
            job = read(receipts / f'{name}-job.json')
            if ((request['operation'], request['parent'], job['id'], job['dataset_id']) !=
                    (operation, dataset_id, row['job_id'], dataset_id) or row['teacher_model_name'] != HIGH
                    or row['llm_as_a_judge_model_name'] != 'zai.glm-5.3-low-thinking'):
                raise ValueError(f'{name}: run ID, dataset or common teacher and judge changed')
            if requested:
                tuning = row['training_configuration']
                if (request['config_sha256'] != digest(requested) or config_fields(requested, 'tuning', tuple(tuning)) != tuning
                        or job['source'] != 'dataset'):
                    raise ValueError(f'{name}: wrong training settings or native lineage')
                settings.add(compact(tuning))
            records[name] = {'arm': name, 'model': model, 'train_rows': size, 'dataset_id': dataset_id,
                             'prediction_export_sha256': row['sha256']['predictions.jsonl'],
                             'training_file_sha256': train_sha, 'mechanical_counts': arm['counts'], **row}
        if len(settings) != 1 or len({row['job_id'] for row in records.values()}) != 7:
            raise ValueError('Expected six distinct students with the same settings and one separate teacher')
        write(stage / 'native.json', {
            'test_notes': 100, 'audit_notes': 60, 'primary_audit_sha256': digest(primary), 'finalists': selected,
            'source_lock_sha256': digest(lock), 'references_sha256': digest(references), 'teacher_arm': TEACHER,
            'measure_summary_sha256': digest(stage / 'measure-summary.json'), 'records': records,
            'paired': summary['paired']})
        stage.rename(out)


def selection(native, graded, out):
    cohort = read(native)
    audit = read(graded)
    arms = cohort['records']
    if (set(audit['arms']) != set(arms) or audit['source_notes'] != 60 or audit['test_notes'] != 100
            or audit['source_lock_sha256'] != cohort['source_lock_sha256'] or not audit['native_grading_archives']
            or audit['grader'] != 'moonshotai.kimi-k3.1-pro'
            or audit['fixed_teacher_export'] != TEACHER + '=' + arms[TEACHER]['prediction_export_sha256']):
        raise ValueError('Audit model, source cohort, first teacher or native grading proof differ')
    for name, result in audit['arms'].items():
        if (result['prediction_export_sha256'] != arms[name]['prediction_export_sha256']
                or result['notes'] != 60 or result['strict_full_denominator'] != 60 or result['unresolved']):
            raise ValueError(f'{name}: require the measured export and resolved grades for all usable drafts')
    ranked = [name for name in arms if name != TEACHER]
    def order(name):
        scored = audit['arms'][name]
        return (scored['critical_error_or_unusable_cases'], -scored['source_grounded_passes'],
                STUDENTS.index(arms[name]['model']), -arms[name]['score'], arms[name]['train_rows'])
    ranked.sort(key=order)
    winner = arms[ranked[0]]
    write(out, {'winner': winner, 'ranking': ranked, 'source_lock_sha256': cohort['source_lock_sha256'],
                'facts_lock_sha256': audit['facts_lock_sha256'], 'native_results_sha256': digest(native),
                'primary_audit_sha256': cohort['primary_audit_sha256'], 'scaled_audit_sha256': digest(graded),
                'notes': audit['source_notes'], 'selection_metrics': {name: {
                    'critical_error_or_unusable_cases': audit['arms'][name]['critical_error_or_unusable_cases'],
                    'strict_passes': audit['arms'][name]['source_grounded_passes'],
                    'native_score': arms[name]['score']} for name in ranked}})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest='action', required=True)
    p = cmd.add_parser('datasets')
    p.add_argument('--run', type=Path, default=DEFAULT_RUN)
    p.add_argument('--out', type=Path, required=True)
    p = cmd.add_parser('measure')
    p.add_argument('--run', type=Path, default=DEFAULT_RUN)
    p.add_argument('--primary-audit', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p = cmd.add_parser('rank')
    p.add_argument('--native', type=Path, required=True)
    p.add_argument('--audit', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'datasets':
        dataset_report(args.run, args.out)
    elif args.action == 'measure':
        certify(args.run, args.primary_audit, args.out)
    else:
        selection(args.native, args.audit, args.out)
