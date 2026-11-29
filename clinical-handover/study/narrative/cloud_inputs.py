"""Build immutable local inputs for Distil's trace labeling and matched student jobs."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
STUDENTS = ("Qwen3-0.6B", "Qwen3.5-0.8B", "Qwen3.5-2B", "Qwen3.5-4B")
HIGH = "zai.glm-5.3-high-thinking"
TRACE_INSTRUCTIONS = (
    "Keep the entire numbered user note exactly as submitted. Write the final narrative "
    "handover as the target, following the task description. Copy no clinical facts from "
    "the worked example. Use only the source numbered excerpts for this patient. Preserve "
    "pending actions, exact measurements, timing, status and who did, recorded or reported "
    "each action. Cite only the excerpt numbers that actually support each paragraph. "
    "Do not edit, translate, paraphrase or renumber any user excerpt, including placeholders. "
    "Keep the note's written numeric literals exactly, including dates and ratios. "
    "Return the final JSON envelope with prose and evidence IDs. Omit private reasoning."
)
PLACEHOLDER = '{"unlabeled":true}'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def config(student):
    text = (HERE / 'config.yaml').read_text(encoding='utf-8')
    return text.replace('student_model_name: Qwen3.5-4B', f'student_model_name: {student}')


def write_text(path, text):
    path.write_text(text, encoding='utf-8', newline='\n')


def build(args):
    if args.teacher_inputs and (args.train or args.test):
        raise ValueError('A fixed-input labeling bundle must contain only unlabeled prompts')
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        target = Path(temporary) / 'bundle'
        target.mkdir()
        result = write_bundle(args, target)
        target.rename(args.output)
    return result


def write_bundle(args, target):
    description = json.loads((HERE / 'job_description.json').read_bytes())
    text = config(args.student)
    copied = []
    inputs = args.traces or args.teacher_inputs
    if inputs:
        seen = set()
        labeled = []
        for line in inputs.read_text(encoding='utf-8-sig').splitlines():
            record = json.loads(line)
            messages = record['messages']
            if (len(messages) != 1 or messages[0]['role'] != 'user' or
                    not messages[0]['content'].startswith('[1] ') or messages[0]['content'] in seen):
                raise ValueError('Expected unique, numbered, input-only notes')
            seen.add(messages[0]['content'])
            if args.teacher_inputs:
                labeled.append({'messages': [messages[0], {'role': 'assistant', 'content': PLACEHOLDER}]})
        if not seen:
            raise ValueError('No trace inputs')
    if args.traces:
        description['trace_processing_instructions'] = TRACE_INSTRUCTIONS
        text += ('trace_processing:\n  observation_format: openai_messages\n'
                 f'  teacher_model_name: {HIGH}\n  relevance_filtering: false\n'
                 f'  num_{args.split}_relabelled: {len(seen)}\n')
        copied.append((args.traces, 'traces.jsonl'))
    if args.teacher_inputs:
        # The teacher-evaluation export preserves the exact user prompt. Its prediction
        # becomes a candidate reference. Its score against this placeholder is discarded.
        description['llm_as_a_judge_instructions'] = 'This is a labeling interface with a placeholder reference. Return <score>1</score> for a JSON object and <score>0</score> otherwise.'
        write_text(target / 'test.jsonl', ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in labeled))
    if args.train:
        copied.append((args.train, 'train.jsonl'))
    if args.test:
        copied.append((args.test, 'test.jsonl'))
    if not copied and not args.teacher_inputs:
        raise ValueError('Supply traces or labeled rows')
    for source, filename in copied:
        shutil.copyfile(source, target / filename)
    write_text(target / 'config.yaml', text)
    write_text(target / 'job_description.json', json.dumps(description, ensure_ascii=False, indent=2) + '\n')
    return {p.name: sha(p) for p in sorted(target.iterdir())}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--traces', type=Path)
    inputs.add_argument('--teacher-inputs', type=Path)
    parser.add_argument('--split', choices=['train', 'test'], default='train')
    parser.add_argument('--train', type=Path)
    parser.add_argument('--test', type=Path)
    parser.add_argument('--student', choices=STUDENTS, default=STUDENTS[-1])
    print(json.dumps(build(parser.parse_args()), indent=2))
