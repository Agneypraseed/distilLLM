"""Recover fixed-input narrative labels from teacher predictions. Placeholder scores are discarded."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from cloud_inputs import HERE, PLACEHOLDER

sys.path.insert(0, str(HERE / 'evaluation'))
from evaluate import admissible, compact, file_sha, load_cases, messages, read_rows, structural, write_json, write_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--split', choices=['train','development','test'], required=True)
    parser.add_argument('--predictions', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cases = load_cases(args.manifest,args.split)
    by_note = {case.numbered:case for case in cases}
    if len(by_note) != len(cases):
        raise ValueError('Duplicate evaluation source')
    prompt = json.loads((HERE/'job_description.json').read_bytes())['task_description']
    accepted, rejected = {}, {}
    for path in args.predictions:
        seen = set()
        for item in read_rows(path):
            turns = messages(item,'prompt')
            if len(turns) != 2 or turns[0] != ('system',prompt) or turns[1][0] != 'user':
                raise ValueError('Changed source task or prediction context')
            note = turns[1][1]
            if note not in by_note or note in seen or note in accepted:
                raise ValueError('Unexpected or duplicate source')
            seen.add(note)
            if item.get('completion') != {'role':'assistant','content':PLACEHOLDER}:
                raise ValueError('Unexpected interface reference')
            prediction = item.get('prediction') or {}
            text = prediction.get('content','')
            metrics = structural(text,by_note[note].spans,item.get('finish_reason','stop'))
            if prediction.get('role')=='assistant' and admissible(metrics):
                accepted[note] = {'messages':[{'role':'user','content':note},{'role':'assistant','content':text}]}
                rejected.pop(note,None)
            else:
                rejected[note] = metrics.get('issue','unusable response')
    args.out.mkdir(parents=True,exist_ok=False)
    write_rows(args.out/'accepted.jsonl',[accepted[c.numbered] for c in cases if c.numbered in accepted])
    missing=[{'case_id':c.case_id,'issue':rejected.get(c.numbered,'missing prediction')} for c in cases if c.numbered not in accepted]
    write_rows(args.out/'rejected.jsonl',missing)
    write_rows(args.out/'retry-inputs.jsonl',[{'messages':[{'role':'user','content':c.numbered}]} for c in cases if c.numbered not in accepted])
    summary={'cases':len(cases),'accepted':len(accepted),'needs_reference':len(missing),'issues':dict(Counter(r['issue'] for r in missing)),
             'manifest_sha256':file_sha(args.manifest),'exports':[file_sha(p) for p in args.predictions]}
    write_json(args.out/'summary.json',summary)
    print(compact(summary))


if __name__=='__main__':
    main()
