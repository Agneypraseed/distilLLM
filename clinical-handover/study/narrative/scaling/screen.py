"""Bind returned GLM labels and independent quality reviews to their original ordered source batches."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


NARRATIVE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(NARRATIVE))
from cloud_inputs import HIGH
from distil_jobs import DEFAULT_RUN, digest, identity, read, write
from evaluation.evaluate import config_fields
from label_gate import MODEL as QUALITY_MODEL


def native_export(run, name, filename, teacher):
    directory = run / 'downloads' / name
    manifest = read(directory / 'export-manifest.json')
    job = read(run / 'receipts' / f'{name}-job.json')
    path = directory / filename
    if (job['id'] != manifest['job_id'] or manifest['status'] != 'JOB_SUCCESS'
            or manifest['files'].get(filename) != digest(path)):
        raise ValueError(f'{name}: completed job does not identify the exported {filename}')
    config = directory / 'config.yaml'
    if (manifest['files'].get('config.yaml') != digest(config)
            or config_fields(config, 'base', ('teacher_model_name',))['teacher_model_name'] != teacher):
        raise ValueError(f'{name}: generation model differs from the requested {teacher}')
    return path


def bound_output(out, inputs, script, arguments):
    if out.exists():
        proof = read(out / 'inputs-lock.json')
        if proof['inputs'] != inputs or any(digest(out / filename) != sha for filename, sha in proof['outputs'].items()):
            raise ValueError(f'Input or output has changed for {out}')
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / 'stage'
        subprocess.run([sys.executable, '-B', str(script), *map(str, arguments), '--out', str(stage)],
                       check=True, stdout=subprocess.DEVNULL)
        outputs = {p.relative_to(stage).as_posix(): digest(p) for p in sorted(stage.rglob('*')) if p.is_file()}
        write(stage / 'inputs-lock.json', {'inputs': inputs, 'outputs': outputs})
        stage.rename(out)


def finished_review(run, name):
    if (run / 'downloads' / name / 'export-manifest.json').is_file():
        return native_export(run, name, 'predictions.jsonl', QUALITY_MODEL)
    receipts = run / 'receipts'
    status = read(receipts / f'{name}-terminal.json')
    if (status['job_id'] != read(receipts / f'{name}-job.json')['id']
            or status['status'] not in {'JOB_FAILURE', 'JOB_FAILED', 'JOB_CANCELLED', 'JOB_CANCELED'}):
        raise ValueError(f'{name}: expected an actual terminal failure or a successful review export')
    return None


def teacher_export(run, name):
    if (run / 'downloads' / name / 'export-manifest.json').exists():
        return native_export(run, name, 'predictions.jsonl', HIGH)
    receipts = run / 'receipts'
    attempt = name + '-retry'
    first = read(receipts / f'{name}-job.json')
    terminal = read(receipts / f'{name}-terminal.json')
    original_request = read(receipts / f'{name}-request.json')
    retry_job = read(receipts / f'{attempt}-job.json')
    if terminal['job_id'] != first['id'] or terminal['status'] not in {'JOB_FAILURE', 'JOB_FAILED'}:
        raise ValueError(f'{name}: expected a verified failed teacher job before accepting its replacement')
    if (read(receipts / f'{attempt}-request.json') != original_request or first['id'] == retry_job['id']
            or retry_job['dataset_id'] != original_request['parent']):
        raise ValueError(f'{name}: substitute teacher run differs from the immutable first request')
    return native_export(run, attempt, 'predictions.jsonl', HIGH)


def reconcile(run, action, name, accepted):
    scale = run / 'scaling'
    initial = 'gate-' + name
    retry = initial + '-retry'
    packet = scale / 'quality' / retry
    script = NARRATIVE / 'label_gate.py'
    first = finished_review(run, initial)
    inputs = {'candidate_rows': digest(accepted), 'first': digest(first) if first else 'native failure'}
    if action == 'retry':
        args = ['retry', '--predictions', first] if first else ['prepare']
        bound_output(packet, inputs, script, [*args, '--rows', accepted])
        return {'batch': name, 'retry_rows': len((packet / 'dataset/test.jsonl').read_bytes().splitlines())
                if (packet / 'dataset/test.jsonl').exists() else 0}
    if read(packet / 'inputs-lock.json')['inputs'] != inputs:
        raise ValueError(f'{name}: correction packet no longer matches the first review')
    second = finished_review(run, retry) if (packet / 'dataset/test.jsonl').exists() else None
    exports = [p for p in (first, second) if p is not None]
    if not exports:
        raise ValueError(f'{name}: neither native attempt returned any review archive')
    inputs['retry'] = digest(second) if second else None
    out = scale / 'checked' / 'reconciled' / initial
    bound_output(out, inputs, script, ['collect', '--rows', accepted, '--predictions', *exports])
    summary = read(out / 'summary.json')
    return {'batch': name, 'accepted': summary['counts'].get('accept', 0),
            'unresolved_after_retry': summary['unresolved'], 'reviewed': summary['reviewed']}


def screen(run, partitions, action, name):
    scale = run / 'scaling'
    checked = scale / 'checked' / 'labels' / name
    gate = 'gate-' + name
    quality = scale / 'quality' / gate
    accepted = checked / 'accepted.jsonl'
    if action in ('retry', 'finalize'):
        return reconcile(run, action, name, accepted)
    if action == 'prepare':
        operation = read(run / 'receipts' / f'{name}-request.json')['operation']
        manifest = partitions / name / 'manifest.jsonl'
        arguments = ['--manifest', manifest, '--split', 'train']
        binding = {'source': digest(manifest)}
        if operation == 'teacher':
            raw = teacher_export(run, name)
            script = NARRATIVE / 'fixed_labels.py'
            arguments += ['--predictions', raw, '--restore-cited-dates']
            binding['target_normalization'] = 'exact-date-in-cited-excerpt-v1'
        elif operation == 'label-train':
            raw = native_export(run, name, 'train.jsonl', HIGH)
            trace_config = run / 'downloads' / name / 'config.yaml'
            if config_fields(trace_config, 'trace_processing', ('teacher_model_name',))['teacher_model_name'] != HIGH:
                raise ValueError(f'{name}: trace relabeling teacher differs from the writing teacher')
            script = NARRATIVE / 'evaluation' / 'evaluate.py'
            arguments = ['collect-labels', *arguments, '--rows', raw]
        else:
            raise ValueError(f'{name}: expected a High Thinking source-labeling operation')
        binding['native'] = digest(raw)
        bound_output(checked, binding, script, arguments)
        count = len(accepted.read_bytes().splitlines())
        if count:
            bound_output(quality, {'candidate_rows': digest(accepted)}, NARRATIVE / 'label_gate.py',
                         ['prepare', '--rows', accepted])
        return {'batch': name, 'mechanically_eligible': count, 'quality_bundle': gate if count else None}
    export = native_export(run, gate, 'predictions.jsonl', QUALITY_MODEL)
    out = scale / 'checked' / 'gates' / gate
    bound_output(out, {'candidate_rows': digest(accepted), 'native': digest(export)}, NARRATIVE / 'label_gate.py',
                 ['collect', '--rows', accepted, '--predictions', export])
    summary = read(out / 'summary.json')
    return {'batch': name, 'expected_verdicts': summary['expected'], 'unresolved': summary['unresolved'],
            'accepted': summary['counts'].get('accept', 0)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'collect', 'retry', 'finalize'])
    parser.add_argument('names', nargs='+', type=identity)
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--partitions', type=Path, help='Source manifests indexed by batch name')
    args = parser.parse_args()
    if len(set(args.names)) != len(args.names):
        parser.error('Each batch must occur exactly once')
    parent = args.partitions or args.run / 'scaling' / 'partitions'
    with ThreadPoolExecutor(max_workers=3) as pool:
        for row in pool.map(lambda name: screen(args.run, parent, args.action, name), args.names):
            print(json.dumps(row), flush=True)
