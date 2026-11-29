"""Recover fixed-input narrative labels from teacher predictions. Placeholder scores are discarded."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from cloud_inputs import HERE, PLACEHOLDER

sys.path.insert(0, str(HERE / 'evaluation'))
from evaluate import admissible, compact, digest, file_sha, load_cases, messages, read_rows, strict_object, structural, write_json, write_rows
from reference_repair import restore_dates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--split', choices=['train','development','test'], required=True)
    parser.add_argument('--predictions', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--restore-cited-dates', action='store_true',
                        help='For training targets, restore a fully specified date to its exact form in an already cited line')
    args = parser.parse_args()
    if args.restore_cited_dates and args.split != 'train':
        parser.error('--restore-cited-dates applies to training targets')
    cases = load_cases(args.manifest,args.split)
    by_note = {case.numbered:case for case in cases}
    if len(by_note) != len(cases):
        raise ValueError('Duplicate evaluation source')
    prompt = json.loads((HERE/'job_description.json').read_bytes())['task_description']
    accepted, rejected, date_edits = {}, {}, []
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
            case = by_note[note]
            finish = item.get('finish_reason','stop')
            metrics = structural(text, case.spans, finish)
            if (args.restore_cited_dates and prediction.get('role') == 'assistant'
                    and metrics.get('issue') == 'Unmatched numerical finding' and metrics['json_object']):
                report = strict_object(text)
                edits = restore_dates(report, case)
                if edits:
                    candidate = compact(report)
                    repaired = structural(candidate, case.spans, finish)
                    if admissible(repaired):
                        date_edits.append({'case_id': case.case_id, 'native_target_sha256': digest(text),
                                           'repaired_target_sha256': digest(candidate), 'operations': edits})
                        text, metrics = candidate, repaired
            if prediction.get('role')=='assistant' and admissible(metrics):
                accepted[note] = {'messages':[{'role':'user','content':note},{'role':'assistant','content':text}]}
                rejected.pop(note,None)
            else:
                issue = metrics['issue']
                if not issue:
                    if not metrics['plain_prose']:
                        issue = 'non-prose paragraph text'
                    elif not metrics['unique_citations_per_paragraph']:
                        issue = 'duplicate citation within a paragraph'
                    else:
                        issue = 'unexpected prediction role'
                rejected[note] = issue
    args.out.mkdir(parents=True,exist_ok=False)
    write_rows(args.out/'accepted.jsonl',[accepted[c.numbered] for c in cases if c.numbered in accepted])
    missing=[{'case_id':c.case_id,'issue':rejected.get(c.numbered,'missing prediction')} for c in cases if c.numbered not in accepted]
    write_rows(args.out/'rejected.jsonl',missing)
    write_rows(args.out/'retry-inputs.jsonl',[{'messages':[{'role':'user','content':c.numbered}]} for c in cases if c.numbered not in accepted])
    summary={'cases':len(cases),'accepted':len(accepted),'needs_reference':len(missing),'issues':dict(Counter(r['issue'] for r in missing)),
             'manifest_sha256':file_sha(args.manifest),'exports':[file_sha(p) for p in args.predictions]}
    if args.restore_cited_dates:
        edits_path = args.out/'cited-date-edits.jsonl'
        write_rows(edits_path, date_edits)
        summary.update(accepted_after_cited_date_repair=len(date_edits), date_edits_sha256=file_sha(edits_path))
    write_json(args.out/'summary.json',summary)
    print(compact(summary))


if __name__=='__main__':
    main()
