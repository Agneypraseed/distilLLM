"""Partition frozen inputs into source-stratified, nonoverlapping Distil labeling batches."""

import argparse
from collections import Counter, defaultdict, deque
import json
from pathlib import Path
from types import SimpleNamespace

from cloud_inputs import STUDENTS, build, sha


def rows(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8-sig').splitlines() if s]


def dump(path, records):
    path.write_text(''.join(json.dumps(row, ensure_ascii=False, separators=(',', ':'))+'\n' for row in records), encoding='utf-8', newline='\n')


def source_order(pairs):
    sources = defaultdict(deque)
    for pair in pairs:
        sources[pair[0]['source_type']].append(pair)
    ordered = []
    while sources:
        for key in sorted(sources):
            ordered.append(sources[key].popleft())
            if not sources[key]:
                del sources[key]
    return ordered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--size', type=int, default=384)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    train = run / 'inputs' / 'train'
    all_pairs = list(zip(rows(train/'manifest.jsonl'), rows(train/'inputs.jsonl'), strict=True))
    preview = rows(run/'inputs/smoke/inputs.jsonl')
    if [p[1] for p in all_pairs[:len(preview)]] != preview:
        raise ValueError('Training pool does not start with the exact submitted smoke')
    if not 1 <= args.size <= 1000:
        raise ValueError('Batch size must be 1–1000')
    remaining = all_pairs[len(preview):]
    eligible = source_order(remaining)
    check = eligible[:128]
    reserved = {meta['case_id'] for meta,_ in check}
    rest = [p for p in remaining if p[0]['case_id'] not in reserved]
    groups = [('mixed-preview',check)] + [(f'production-{i//args.size+1:02d}', rest[i:i+args.size]) for i in range(0,len(rest),args.size)]
    for name in ['development','test']:
        src = run / 'inputs' / name
        groups.append((f'{name}-refs', list(zip(rows(src/'manifest.jsonl'), rows(src/'inputs.jsonl'), strict=True))))
    plan = []
    for name, pairs in groups:
        folder = run / 'partitions' / name
        folder.mkdir(parents=True, exist_ok=False)
        dump(folder/'manifest.jsonl',[p[0] for p in pairs])
        dump(folder/'inputs.jsonl',[p[1] for p in pairs])
        fixed = name.endswith('-refs')
        hashes = build(SimpleNamespace(output=run/'bundles'/name,student=STUDENTS[-1],split='train',
                    train=None,test=None,teacher_inputs=folder/'inputs.jsonl' if fixed else None,
                    traces=None if fixed else folder/'inputs.jsonl'))
        plan.append({'name':name,'rows':len(pairs),'sources':dict(Counter(p[0]['source_type'] for p in pairs)),
                     'input_sha256':sha(folder/'inputs.jsonl'),'manifest_sha256':sha(folder/'manifest.jsonl'),'bundle':hashes})
    path = run/'partitions/plan.json'
    path.write_text(json.dumps(plan,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps([{k:item[k] for k in ('name','rows','sources')} for item in plan]))


if __name__ == '__main__':
    main()
