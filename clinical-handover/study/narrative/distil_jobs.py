"""Submit quoted Distil study jobs and preserve the provider's unmodified JSON receipts."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
DEFAULT_RUN = HERE.parents[3] / '.trial-tools' / 'narrative-study'
OPERATIONS = {
    'label-train': ('dataset', 'relabel-traces-train'),
    'label-test': ('dataset', 'relabel-traces-test'),
    'generate-train': ('dataset', 'generate-synthetic-data-train'),
    'teacher': ('teacher-evaluation', 'create-from-dataset'),
    'student': ('slm', 'create-from-dataset'),
}
KINDS = ('dataset', 'teacher-evaluation', 'slm')


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cli(*args):
    native = shutil.which('distil')
    if native:
        command = [native]
    elif os.name == 'nt':
        command = ['wsl.exe']
        distro = os.environ.get('DISTIL_WSL_DISTRO')
        if distro:
            command.extend(['-d', distro])
        binary = os.environ.get('DISTIL_WSL_BIN')
        if binary:
            command.extend(['--exec', binary])
        else:
            command.extend(['--exec', 'sh', '-c',
                            'if command -v distil >/dev/null; then exec distil "$@"; fi; '
                            'exec "$HOME/.local/bin/distil" "$@"', 'distil'])
    else:
        raise RuntimeError('Install or put the Distil CLI on PATH.')
    for value in args:
        if isinstance(value, Path):
            path = value.resolve()
            value = (f'/mnt/{path.drive[0].lower()}/' + '/'.join(path.parts[1:])
                     if not native and os.name == 'nt' else str(path))
        command.append(str(value))
    result = subprocess.run([*command, '--output', 'json'], capture_output=True, timeout=360)
    if result.returncode:
        diagnostic = (result.stderr or result.stdout).decode('utf-8', 'replace')
        raise RuntimeError(diagnostic.strip()[:1400])
    return json.loads(result.stdout)


def identity(key):
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,79}', key):
        raise ValueError('Invalid local receipt name')
    return key


def once(receipt, action):
    if receipt.exists():
        return read(receipt)
    pending = receipt.with_suffix('.pending')
    # If the client is interrupted after submission, look the job up before retrying.
    with pending.open('x', encoding='utf-8') as lock:
        lock.write(receipt.name + '\n')
    result = action()
    write(receipt, result)
    pending.unlink()
    return result


def paid_args(request):
    result = [*OPERATIONS[request['operation']], request['parent']]
    if 'config' in request:
        path = Path(request['config'])
        if digest(path) != request['config_sha256']:
            raise ValueError('Config changed since the quote')
        result.extend(['--config', path])
    return result


def collect(run, kind, name, job_id):
    state = cli(kind, 'status', job_id)
    if state['status'] != 'JOB_SUCCESS':
        if state['status'] in ('JOB_FAILURE', 'JOB_FAILED', 'JOB_CANCELLED', 'JOB_CANCELED'):
            receipts = run / 'receipts'
            write(receipts / f'{name}-terminal.json', {'job_id': job_id, 'status': state['status']})
            try:
                logs = cli(kind, 'logs', job_id)
            except RuntimeError:
                # A failed evaluation can terminate before the provider creates a worker log.
                return state
            write(receipts / f'{name}-failure.json', logs)
        return state
    destination = run / 'downloads' / name
    destination.mkdir(parents=True, exist_ok=True)
    manifest = destination / 'export-manifest.json'
    if manifest.exists():
        previous = read(manifest)
        if previous['job_id'] == job_id and all(digest(destination / p) == h for p, h in previous['files'].items()):
            return previous
        raise ValueError('Existing export differs from its manifest')
    with TemporaryDirectory(dir=destination.parent) as stage:
        stage = Path(stage)
        if kind == 'dataset':
            cli(kind, 'download', job_id, '--destination', stage)
        else:
            cli(kind, 'download-predictions', job_id, '--file-name', stage / 'predictions.jsonl')
            cli(kind, 'download-metadata', job_id, '--destination', stage)
            write(stage / 'metrics.json', cli(kind, 'metrics', job_id))
            if kind == 'slm':
                (stage / 'worker.log').write_text(cli(kind, 'logs', job_id)['logs'], encoding='utf-8')
        files = {p.name: digest(p) for p in stage.iterdir() if p.is_file()}
        if not any(p.endswith('.jsonl') for p in files):
            raise ValueError('Provider did not export rows')
        for p in files:
            (stage / p).replace(destination / p)
        value = {'job_id': job_id, 'kind': kind, 'status': state['status'], 'files': files}
        write(manifest, value)
        return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    sub = parser.add_subparsers(dest='action', required=True)
    for action in ('balance', 'upload', 'download-root', 'quote', 'submit', 'status', 'collect'):
        cmd = sub.add_parser(action)
        cmd.add_argument('name', type=identity)
        if action == 'upload':
            cmd.add_argument('--bundle', type=Path)
        if action == 'quote':
            cmd.add_argument('operation', choices=OPERATIONS)
            cmd.add_argument('parent')
            cmd.add_argument('--config', type=Path)
        if action in ('status', 'collect'):
            cmd.add_argument('kind', choices=KINDS)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    receipts = run / 'receipts'
    receipts.mkdir(parents=True, exist_ok=True)
    key = args.name
    job_path = receipts / f'{key}-job.json'
    quote_path = receipts / f'{key}-quote.json'
    request_path = receipts / f'{key}-request.json'
    if args.action == 'balance':
        result = cli('billing', 'balance')
        write(receipts / f'{key}-balance.json', result)
    elif args.action == 'upload':
        bundle = args.bundle or run / 'bundles' / key
        source = {p.name: digest(p) for p in sorted(bundle.iterdir()) if p.is_file()}
        original = receipts / f'{key}-inputs.json'
        if original.exists() and read(original) != source:
            raise ValueError('The bundle name already identifies different files')
        write(original, source)
        result = once(receipts / f'{key}-root.json', lambda: cli('dataset', 'create', '--data', bundle))
    elif args.action == 'download-root':
        result = collect(run, 'dataset', key, read(receipts / f'{key}-root.json')['id'])
    elif args.action == 'quote':
        request = {'operation': args.operation, 'parent': args.parent}
        if args.config:
            request.update(config=str(args.config.resolve()), config_sha256=digest(args.config))
        if request_path.exists() and read(request_path) != request:
            raise ValueError('The job name already identifies a different request')
        if job_path.exists():
            raise ValueError('This job was already submitted')
        write(request_path, request)
        result = cli(*paid_args(request), '--dry-run')
        write(quote_path, result)
    elif args.action == 'submit':
        request, quote = read(request_path), read(quote_path)
        if not quote['sufficient_balance']:
            raise ValueError('Insufficient prepaid balance on the quote')
        def submit():
            return cli(*paid_args(request))
        result = once(job_path, submit)
    else:
        job_id = read(job_path)['id']
        result = (cli(args.kind, 'status', job_id) if args.action == 'status'
                  else collect(run, args.kind, key, job_id))
    print(json.dumps(result, ensure_ascii=True))


if __name__ == '__main__':
    main()
