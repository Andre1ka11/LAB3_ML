"""Recompute the four-model temperature comparison using saved journals only."""

import hashlib
import json
from collections import Counter
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import numpy as np
from scipy.stats import binomtest

from analysis_common import auto_correct, classification_metrics, read_lines, write_csv, write_json
from deepseek_runner import parse_response

MODELS = {
    'YandexGPT': ('yandex/yandex-v1', 'yandex/yandex-temperature-07-v1'),
    'DeepSeek': ('deepseek/deepseek-v1', 'deepseek/deepseek-temperature-07-v1'),
    'GigaChat-2': ('gigachat/gigachat-2-v1', 'gigachat'),
    'Qwen3-4B': ('local/qwen3-4b-q4-v1', 'local'),
}
CLOUD = {'YandexGPT', 'DeepSeek'}


def temperatures():
    return [(0, 1), *((0.7, repeat) for repeat in range(1, 6))]


def responses(events, key):
    starts = {event[key]: event for event in events if event['event'] == 'started'}
    seen = set()
    for event in events:
        if event['event'] == 'response':
            event_id = event[key]
            assert event_id not in seen, ('duplicate response', event_id)
            seen.add(event_id)
            yield starts[event_id]['request'], event


def unpack_request(payload):
    if 'messages' in payload:
        assert [msg['role'] for msg in payload['messages']] == ['system', 'user']
        return (*(msg['content'] for msg in payload['messages']), payload['max_tokens'])
    return payload['instructions'], payload['input'], payload['max_output_tokens']


def check_request(payload, system, prompt, temperature):
    assert unpack_request(payload) == (system, prompt, 4096)
    assert payload['temperature'] == temperature


def compatible(task, a, b):
    if task['type'] == 'B' or task['id'] == 'A06' or task['answer_kind'] == 'insufficient_data':
        return type(a) == type(b) and a == b
    tolerance = task['tolerance']
    return abs(a - b) <= tolerance['absolute'] + tolerance['relative'] * max(abs(a), abs(b))


def vote(task, values):
    """Apply the archive's tolerance rule, with no reference answer in the vote."""
    for size in range(len(values), 2, -1):
        groups = [
            group for group in combinations(values, size)
            if all(compatible(task, a, b) for a, b in combinations(group, 2))
        ]
        if not groups:
            continue
        exact = task['type'] == 'B' or task['id'] == 'A06' or task['answer_kind'] == 'insufficient_data'
        representatives = [group[0] if exact else median(group) for group in groups]
        if all(compatible(task, a, b) for a, b in combinations(representatives, 2)):
            return {'answer': representatives[0]}
        break
    return None


def summarize(model, by_task, tasks):
    details = []
    for tid, task in tasks.items():
        control = by_task[tid, 0, 1]
        repeats = [by_task[tid, 0.7, i] for i in range(1, 6)]
        valid = [record['parsed']['answer'] for record in repeats if record['parsed'] is not None]
        majority = vote(task, valid)
        details.append({
            'model': model, 'task_id': tid,
            'correct_at_0': auto_correct(task, control['parsed']),
            **{f'correct_at_07_{i}': auto_correct(task, rec['parsed']) for i, rec in enumerate(repeats, 1)},
            'majority_answer': majority['answer'] if majority else None,
            'majority_correct': auto_correct(task, majority),
            'majority_found': majority is not None,
            'valid_at_07': len(valid),
            'valid_answers_disagree': any(not compatible(task, a, b) for a, b in combinations(valid, 2)),
        })
    per_repeat = [sum(r[f'correct_at_07_{i}'] for r in details) for i in range(1, 6)]
    improved = sum(not r['correct_at_0'] and r['correct_at_07_1'] for r in details)
    worsened = sum(r['correct_at_0'] and not r['correct_at_07_1'] for r in details)
    deltas = np.array([int(r['correct_at_07_1']) - int(r['correct_at_0']) for r in details])
    boot_indices = np.random.default_rng(42).integers(0, len(deltas), (1000, len(deltas)))
    low, high = np.quantile(deltas[boot_indices].mean(axis=1), [.025, .975])
    return {
        'model': model, 'control': 'historical' if model in CLOUD else 'fresh',
        'tasks': len(details), 'correct_at_0': sum(r['correct_at_0'] for r in details),
        'correct_first_at_07': per_repeat[0], 'correct_per_repeat_at_07': per_repeat,
        'correct_all_at_07': sum(per_repeat), 'answers_at_07': 5 * len(details),
        'majority_correct': sum(r['majority_correct'] for r in details),
        'majority_found': sum(r['majority_found'] for r in details),
        'tasks_with_disagreement': sum(r['valid_answers_disagree'] for r in details),
        'valid_at_07': sum(r['valid_at_07'] for r in details),
        'improved_first': improved, 'worsened_first': worsened,
        'accuracy_delta_ci': [float(low), float(high)],
        'p_exact_first': binomtest(improved, improved + worsened, .5).pvalue if improved + worsened else 1.0,
        'effective_at_07': sorted({
            str(entry.get('temperature_effective'))
            for (tid, temperature, repeat), entry in by_task.items() if temperature == 0.7
        }),
        'cost_at_07_rub': round(sum(
            entry['cost_rub'] for (tid, temperature, repeat), entry in by_task.items() if temperature == 0.7
        ), 6),
    }, details


def analyze_temperature(source, workspace):
    source, workspace = Path(source), Path(workspace)
    tasks = {t['id']: t for t in read_lines(source / 'data/tasks.jsonl') if t['type'] in ('A', 'B', 'F')}
    assert len(tasks) == 24
    system = (source / 'prompts/system_ru.txt').read_text(encoding='utf-8-sig')
    requests = {r['task_id']: r['user_prompt'] for r in read_lines(source / 'data/requests/bank_ru.jsonl')}
    e_requests = {(r['shots'], r['row_id']): r['user_prompt'] for r in read_lines(source / 'data/requests/classification_ru.jsonl')}
    import csv
    with (source / 'data/classification/test_labels.csv').open(encoding='utf-8-sig', newline='') as f:
        truth = {r['row_id']: int(r['label']) for r in csv.DictReader(f)}
    summary, details, classification, sources = [], [], [], {}
    archive_name = 'LAB3_temperature_2026-11-27.zip'
    archive_dir = workspace / 'results/temperature/archive'
    with ExitStack() as stack:
        if archive_dir.is_dir():
            def read_archive_member(name):
                return (archive_dir / name).read_bytes()
            archive_label = 'results/temperature/archive'
        else:
            zipped = stack.enter_context(ZipFile(workspace.parent / archive_name))
            def read_archive_member(name):
                return zipped.read('temperature_check_2026-11-27/' + name)
            archive_label = archive_name
        manifest = json.loads(read_archive_member('manifest_sha256.json'))

        def archive_file(name):
            data = read_archive_member(name)
            assert hashlib.sha256(data).hexdigest() == manifest[name], ('archive hash mismatch', name)
            return data

        archived_metrics = json.loads(archive_file('analysis/classification.json'))
        for model, (historical, extra) in MODELS.items():
            abf, predictions = {}, {}
            if model in CLOUD:
                old = source / 'results/models' / historical / 'events.jsonl'
                new = workspace / 'results/models' / extra / 'events.jsonl'
                datasets = [(read_lines(old), 'request_id', True), (read_lines(new), 'request_id', False)]
                sources[model] = [f'Исходный журнал {historical}/events.jsonl', f'Повторы {extra}/events.jsonl']
            else:
                member = f'runs/{extra}/events.jsonl'
                datasets = [([json.loads(l) for l in archive_file(member).splitlines()], 'job_id', False)]
                sources[model] = [f'{archive_label}: {member}']

            for events, key, historical_only in datasets:
                for payload, event in responses(events, key):
                    tid = event['task_id']
                    temperature = event['temperature_requested']
                    if tid in tasks and event['stage'] in ('main', 'temperature'):
                        repeat = event.get('repeat', event.get('replicate', 1))
                        check_request(payload, system, requests[tid], temperature)
                        parsed, _ = parse_response(event['raw_response'], tasks[tid]['answer_kind'])
                        if not historical_only:
                            assert parsed == event['parsed']
                        if model == 'GigaChat-2':
                            assert event['temperature_effective'] is None
                        else:
                            assert event['temperature_effective'] == temperature
                        index = (tid, temperature, repeat)
                        assert index not in abf
                        abf[index] = {**event, 'parsed': parsed}
                    elif tid == 'E01' and model not in CLOUD:
                        shots, row_id = event['shots'], event['row_id']
                        check_request(payload, system, e_requests[shots, row_id], temperature)
                        parsed, _ = parse_response(event['raw_response'], 'class')
                        assert parsed == event['parsed']
                        index = (temperature, shots, row_id)
                        assert index not in predictions
                        predictions[index] = parsed['answer'] if parsed else -1

            assert set(abf) == {(tid, t, repeat) for tid in tasks for t, repeat in temperatures()}
            model_summary, model_details = summarize(model, abf, tasks)
            summary.append(model_summary)
            details.extend(model_details)
            if model not in CLOUD:
                assert len(predictions) == 600 and len(truth) == 100
                for temperature in (0, 0.7):
                    for shots in (0, 5, 20):
                        scores = classification_metrics(
                            list(truth.values()), [predictions[temperature, shots, row_id] for row_id in truth]
                        )
                        archived = next(r for r in archived_metrics if (r['model'], r['temperature'], r['shots']) == (model, temperature, shots))
                        assert all(np.isclose(scores[k], archived[k]) for k in ('f1_minority', 'balanced_accuracy', 'accuracy', 'coverage'))
                        classification.append({'model': model, 'temperature': temperature, 'shots': shots, **scores})

    return {'summary': summary, 'tasks': details, 'classification': classification, 'sources': sources}


def export_temperature(result, output):
    output = Path(output)
    write_json(output / 'temperature_summary.json', result)
    write_csv(output / 'temperature_tasks.csv', result['tasks'])
    write_csv(output / 'temperature_classification.csv', result['classification'])
