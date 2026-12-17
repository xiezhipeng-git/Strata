"""Reviewable CPU-only integration for the twelve extra capability cells.

Default --preview audits every frozen attempt and writes a fresh preview directory.
--apply requires that exact reviewed directory, repeats all audits, verifies evidence
hashes and the current matrix hash, then atomically replaces training_results.json.
It never launches GPU work and never renders README.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MATRIX = ROOT / 'training/training_results.json'
RUNNER = HERE / 'run_capabilities.py'
PLAN = HERE / 'frozen_plan_final.json'
INTEGRATION = HERE / 'integration'
LOCK_PATH = ROOT / 'training/matrix_apply_lock.py'
LOCK_SPEC = importlib.util.spec_from_file_location('training_matrix_apply_lock_extra', LOCK_PATH)
LOCK_MODULE = importlib.util.module_from_spec(LOCK_SPEC)
LOCK_SPEC.loader.exec_module(LOCK_MODULE)

TARGETS = {
    'SFT_BaseRSI_r16': ('SFT', 'BaseRSI', 'r16 / α16; FP32 ridge; 2轮; down_proj'),
    'SFT_backprop_step520': ('SFT', '反传', 'step520诊断checkpoint'),
    'SFT_MeZO_step1000': ('SFT', 'MeZO', 'step1000父run中途checkpoint'),
    'SFT_MeZO_step2000': ('SFT', 'MeZO', 'step2000父run中途checkpoint'),
    'SFT_MeZO_linearized': ('SFT', 'MeZO', 'linearized row perturbation'),
}
KEYS = ('quick_arith_hold32', 'id20', 'math_l45_24', 'sud6h_24')
LABELS = {'quick_arith_hold32': 'hold32', 'id20': 'ID20',
          'math_l45_24': 'MATH L4-L5', 'sud6h_24': '6×6高难数独'}
UNMEASURED_STATUS_WHITELIST = {
    ('SFT_BaseRSI_r16', 'quick_arith_hold32'): frozenset({
        '未测', '未测（该行训练I62身份集，未评算术留出）'}),
}
MMLU_DIR = ROOT / 'training/evidence/2026-12-14-mmlu-training'
MMLU_CAP_DIR = ROOT / 'training/evidence/2026-12-14-mmlu-capabilities'
EXPECTED_MMLU_ARMS = frozenset(
    f'{method}_{algo}'
    for algo in ('sft', 'dpo', 'grpo', 'gspo', 'luspo')
    for method in ('mezo', 'backprop'))


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def bytes_sha(raw):
    return hashlib.sha256(raw).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8')


def relative(path):
    return Path(os.path.relpath(Path(path).resolve(), (ROOT / 'training').resolve())).as_posix()


def create_or_equal(path, value):
    raw = encoded(value)
    path = Path(path)
    if path.exists():
        need(path.read_bytes() == raw, f'Existing preview artifact differs: {path}')
    else:
        with path.open('xb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())


def load_runner():
    spec = importlib.util.spec_from_file_location('extra_capability_runner_for_integration', RUNNER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def audit_tasks():
    runner = load_runner()
    module, old = runner.context()
    plan = runner.check_frozen(module, old)
    evidence, reports, task_lookup = {}, {}, {}
    for task in plan['tasks']:
        result = module.completed_attempt(plan, task)
        need(result is not None, f'Extra capability task is incomplete: {task["id"]}')
        folder, report = result
        stored = load(folder / 'verified.json')
        need(stored == report, f'Stored verified report differs on fresh CPU audit: {task["id"]}')
        key = task['id']
        reports[key] = report
        task_lookup[key] = (task, folder)
        for name in ('paired.json', 'generations.jsonl', 'complete.json', 'verified.json', 'launch.json'):
            path = folder / name
            need(path.is_file(), f'Missing task artifact: {path}')
            evidence[path.resolve().as_posix()] = sha(path)
    need(len(reports) == 12, f'Expected twelve complete tasks, found {len(reports)}')
    for path in (RUNNER, PLAN, LOCK_PATH, HERE / 'frozen_plan.json'):
        evidence[path.resolve().as_posix()] = sha(path)
    for rel_path, digest in {**plan['source_sha256'], **plan['prior_evidence_sha256']}.items():
        path = ROOT / rel_path
        need(sha(path) == digest, f'Frozen source/evidence changed: {rel_path}')
        evidence[path.resolve().as_posix()] = digest
    for entry in (*plan['checkpoints'].values(), *plan['inputs'].values()):
        path = ROOT / entry['path']
        need(sha(path) == entry['sha256'], f'Frozen checkpoint/input changed: {entry["path"]}')
        evidence[path.resolve().as_posix()] = entry['sha256']
    need('torch' not in __import__('sys').modules, 'CPU integration unexpectedly imported torch')
    return plan, reports, task_lookup, evidence


def find_target_row(matrix, arm):
    algorithm, method, marker = TARGETS[arm]
    matches = [(i, row) for i, row in enumerate(matrix['rows'])
               if row.get('algorithm') == algorithm and row.get('method') == method
               and marker in row.get('lora_config', '')]
    need(len(matches) == 1, f'Expected exactly one result row for {arm}, got {len(matches)}')
    return matches[0]


def validate_mmlu_integration(matrix):
    meta = matrix.get('mmlu_experiment')
    need(isinstance(meta, dict) and meta.get('single_dataset') is True,
         'MMLU integration metadata missing or not single-dataset')
    evidence_rel = meta.get('evidence')
    need(isinstance(evidence_rel, str) and evidence_rel,
         'MMLU semantic summary path missing')
    summary_path = (ROOT / 'training' / evidence_rel).resolve()
    need(summary_path.is_file() and summary_path.is_relative_to(MMLU_DIR.resolve()),
         'MMLU semantic summary must be inside the MMLU training evidence directory')
    need(sha(summary_path) == meta.get('verification_sha256'),
         'MMLU semantic summary hash differs from matrix metadata')
    summary = load(summary_path)
    need(set(summary.get('arms', {})) == set(EXPECTED_MMLU_ARMS),
         'MMLU semantic summary does not contain the exact ten expected arms')
    need(not summary.get('errors') and not summary.get('pending'),
         'MMLU semantic summary has errors or pending work')
    for arm in EXPECTED_MMLU_ARMS:
        state = summary['arms'][arm]
        need(state.get('complete') is True and state.get('stage') == 'complete',
             f'MMLU arm is not complete: {arm}')
    expected_meta = {
        'protocol_sha256': MMLU_DIR / 'plan.json',
        'amendment_sha256': MMLU_DIR / 'protocol_amendment_bp_dpo_final_only.json',
        'capability_plan_sha256': MMLU_CAP_DIR / 'frozen_plan.json',
        'base_inference_timing_sha256': MMLU_DIR / 'base_inference_timing_verified.json',
    }
    for field, path in expected_meta.items():
        need(path.is_file() and meta.get(field) == sha(path),
             f'MMLU integration metadata hash mismatch: {field}')
    rows = [row for row in matrix.get('rows', [])
            if str(row.get('experiment_id', '')).startswith('mmlu_auxtrain64_')]
    ids = [row.get('experiment_id') for row in rows]
    expected_ids = {f'mmlu_auxtrain64_{arm}' for arm in EXPECTED_MMLU_ARMS}
    need(len(rows) == 10 and len(set(ids)) == 10 and set(ids) == expected_ids,
         'MMLU result rows do not match the exact ten unique experiment IDs')
    by_id = {row['experiment_id']: row for row in rows}
    for arm in EXPECTED_MMLU_ARMS:
        row = by_id[f'mmlu_auxtrain64_{arm}']
        method, algo = arm.split('_', 1)
        expected_method = 'MeZO' if method == 'mezo' else '反传'
        state = summary['arms'][arm]
        need(row.get('algorithm') == algo.upper() and row.get('method') == expected_method,
             f'MMLU row identity differs from its arm: {arm}')
        need(row.get('checkpoint_sha256') == state.get('checkpoint_sha256'),
             f'MMLU row checkpoint differs from semantic summary: {arm}')
        need(set(row.get('scores', {})) == set(KEYS),
             f'MMLU row fixed score keys differ: {arm}')
    return {str(path.resolve()): sha(path) for path in (summary_path, *expected_meta.values())}


def metric(report, evidence_path):
    scores = report['scores']
    value = {key: scores[key] for key in ('base', 'after', 'n', 'gained', 'lost')}
    value.update(role='E', evidence=relative(evidence_path),
                 checkpoint_sha256=report['checkpoint_sha256'],
                 note='独立补充的严格base/adapter配对；逐题全文与token journal已CPU复核；开发集，非盲测。')
    for key in ('base_solid', 'after_solid', 'base_truncated', 'after_truncated',
                'base_repetition', 'after_repetition', 'base_stop', 'after_stop'):
        value[key] = scores[key]
    return value


def compose(matrix, plan, reports, task_lookup, preview):
    need(matrix.get('schema') == 'training-result-matrix-v1', 'Unknown matrix schema')
    need([item['key'] for item in matrix.get('dataset_keys', [])] == list(KEYS), 'Fixed dataset keys changed')
    mmlu_evidence = validate_mmlu_integration(matrix)
    candidate = copy.deepcopy(matrix)
    row_indices = {}
    for arm in TARGETS:
        index, _ = find_target_row(candidate, arm)
        row_indices[arm] = index
    artifact_values = {}
    changed = []
    for task in plan['tasks']:
        task_id, arm, suite = task['id'], task['arm'], task['suite']
        row = candidate['rows'][row_indices[arm]]
        need(set(row.get('scores', {})) == set(KEYS), f'Row keys differ for {arm}')
        score_cell = row['scores'][suite]
        allowed_statuses = UNMEASURED_STATUS_WHITELIST.get((arm, suite), frozenset({'未测'}))
        need(score_cell.get('after') is None and score_cell.get('status') in allowed_statuses,
             f'Refusing to overwrite an existing, not-applicable, or unknown score state: {arm}/{suite}')
        report = reports[task_id]
        original_task, folder = task_lookup[task_id]
        need(original_task == task and report['checkpoint_sha256'] == plan['checkpoints'][arm]['sha256'],
             f'Task/checkpoint provenance mismatch: {task_id}')
        artifact_name = f'{task_id}.json'
        artifact_path = preview / artifact_name
        attempt_rel = relative(folder)
        artifact = dict(schema='extra-capability-task-evidence-v1', plan_sha256=sha(PLAN),
                        task=task, attempt=attempt_rel, checkpoint=plan['checkpoints'][arm],
                        input=plan['inputs'][suite],
                        paired_output=dict(path=relative(folder / 'paired.json'), sha256=sha(folder / 'paired.json')),
                        generation_journal=dict(path=relative(folder / 'generations.jsonl'),
                                                sha256=sha(folder / 'generations.jsonl'),
                                                questions=report['journal']['questions'],
                                                sets=report['journal']['sets'],
                                                matching=report['journal']['matching'],
                                                eos=report['journal']['eos']),
                        verified_report=dict(path=relative(folder / 'verified.json'),
                                             sha256=sha(folder / 'verified.json')),
                        complete_marker=dict(path=relative(folder / 'complete.json'),
                                             sha256=sha(folder / 'complete.json')),
                        scores=report['scores'],
                        paired_question_count=plan['inputs'][suite]['n'],
                        judged_generation_count=sum(len(items) for items in report['per_question'].values()))
        artifact_values[artifact_name] = artifact
        row['scores'][suite] = metric(report, artifact_path)
        row.setdefault('additional_capability_evidence', {})[suite] = relative(artifact_path)
        changed.append(dict(row_1based=row_indices[arm] + 1, arm=arm, key=suite,
                            base=report['scores']['base'], after=report['scores']['after'],
                            n=report['scores']['n'], gained=report['scores']['gained'],
                            lost=report['scores']['lost'], evidence=relative(artifact_path)))
    for arm, index in row_indices.items():
        row = candidate['rows'][index]
        cells = [item for item in changed if item['arm'] == arm]
        need(cells, f'No capability updates were produced for {arm}')
        summary = '；'.join(
            f'{LABELS[item["key"]]} base {item["base"]}/{item["n"]}→adapter {item["after"]}/{item["n"]}'
            f'（+{item["gained"]}/−{item["lost"]}）' for item in cells)
        prior_status = row.get('status') or ''
        prior_display = row.get('display_status') or ''
        if arm == 'SFT_BaseRSI_r16':
            prior_display = prior_display.replace('高难数独未测。', '')
            need('高难数独未测' not in prior_display,
                 'Stale BaseRSI Sudoku status remains after integration')
        elif arm == 'SFT_backprop_step520':
            prior_display = prior_display.replace('ID20、MATH60 L4–L5和6×6数独未测。', '')
            need('ID20、MATH60 L4–L5和6×6数独未测' not in prior_display,
                 'Stale step520 capability status remains after integration')
        elif arm == 'SFT_MeZO_linearized':
            prior_status = prior_status.replace(
                '；6×6高难数独与训练集I62全量自由生成未测。',
                '；训练集I62全量自由生成未测。')
            need('6×6高难数独未测' not in prior_status,
                 'Stale linearized Sudoku status remains after integration')
        update = '本轮补测（严格base/adapter配对；开发集、非盲测）：' + summary
        row['status'] = (prior_status + '；' if prior_status else '') + update
        links = [f'[{LABELS[item["key"]]}逐题证据]({item["evidence"]})' for item in cells]
        row['display_status'] = ((prior_display + '<br>') if prior_display else '') + update + '；证据：' + '；'.join(links)
    # Demonstrate that no unrelated row or top-level field changed.
    changed_indices = set(row_indices.values())
    for index, (before, after) in enumerate(zip(matrix['rows'], candidate['rows'])):
        if index not in changed_indices:
            need(before == after, f'Unrelated result row changed: {index + 1}')
    need(len(matrix['rows']) == len(candidate['rows']), 'Row count changed during capability integration')
    need({k: v for k, v in matrix.items() if k != 'rows'} ==
         {k: v for k, v in candidate.items() if k != 'rows'}, 'Unrelated matrix-level data changed')
    spec = importlib.util.spec_from_file_location('extra_integration_renderer', ROOT / 'training/render_training_results.py')
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)
    renderer.validate_data(candidate)
    return candidate, artifact_values, changed, mmlu_evidence


def build(preview):
    before = MATRIX.read_bytes()
    matrix = json.loads(before.decode('utf-8-sig'))
    plan, reports, task_lookup, evidence = audit_tasks()
    candidate, artifacts, changed, mmlu_evidence = compose(matrix, plan, reports, task_lookup, preview)
    for path, digest in mmlu_evidence.items():
        need(path not in evidence or evidence[path] == digest,
             f'MMLU gate evidence hash conflicts with task manifest: {path}')
        evidence[path] = digest
    for name, value in artifacts.items():
        create_or_equal(preview / name, value)
    candidate_raw = encoded(candidate)
    artifact_hashes = {str((preview / name).resolve()): bytes_sha(encoded(value))
                       for name, value in artifacts.items()}
    report = dict(schema='extra-capabilities-integration-v1', complete=True,
                  source_sha256=bytes_sha(before), plan_sha256=sha(PLAN),
                  runner_sha256=sha(RUNNER), integrator_sha256=sha(__file__),
                  matrix_lock_sha256=sha(LOCK_PATH), verified_task_count=len(reports), changed=changed,
                  evidence_sha256=evidence, preview_artifact_sha256=artifact_hashes,
                  candidate_sha256=bytes_sha(candidate_raw),
                  scope='Fill only the twelve frozen missing cells in five existing checkpoint rows; preserve all other rows and top-level data.',
                  new_json=relative(preview / 'training_results_preview.json'))
    create_or_equal(preview / 'training_results_preview.json', candidate)
    create_or_equal(preview / 'integration_report.json', report)
    return before, candidate_raw, report


def apply_preview(preview, before, candidate_raw, report):
    need(MATRIX.read_bytes() == before, 'Matrix changed after preview generation')
    need(report['source_sha256'] == bytes_sha(before), 'Reviewed preview source hash differs')
    need(report['plan_sha256'] == sha(PLAN) and report['runner_sha256'] == sha(RUNNER),
         'Frozen plan or runner changed since preview')
    need(report['integrator_sha256'] == sha(__file__), 'Integrator changed since preview')
    need(report['matrix_lock_sha256'] == sha(LOCK_PATH), 'Matrix apply-lock helper changed since preview')
    for path, digest in report['evidence_sha256'].items():
        need(sha(path) == digest, f'Raw evidence changed since preview: {path}')
    for path, digest in report['preview_artifact_sha256'].items():
        need(sha(path) == digest, f'Preview task evidence changed: {path}')
    preview_path = preview / 'training_results_preview.json'
    need(preview_path.read_bytes() == candidate_raw, 'Reviewed result preview bytes differ')
    backup = INTEGRATION / ('training_results_backup_' + dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ_') + uuid.uuid4().hex[:8] + '.json')
    with backup.open('xb') as stream:
        stream.write(before)
        stream.flush()
        os.fsync(stream.fileno())
    need(backup.read_bytes() == before, 'Matrix backup verification failed')
    temporary = MATRIX.with_name('.training_results.extra_integration_' + uuid.uuid4().hex + '.tmp')
    with temporary.open('xb') as stream:
        stream.write(candidate_raw)
        stream.flush()
        os.fsync(stream.fileno())
    with LOCK_MODULE.matrix_apply_lock(MATRIX):
        need(sha(LOCK_PATH) == report['matrix_lock_sha256'], 'Matrix apply-lock helper changed immediately before replace')
        for path, digest in report['evidence_sha256'].items():
            need(sha(path) == digest, f'Raw evidence changed immediately before apply: {path}')
        for path, digest in report['preview_artifact_sha256'].items():
            need(sha(path) == digest, f'Preview task evidence changed immediately before apply: {path}')
        need((preview / 'integration_report.json').read_bytes() == encoded(report),
             'Reviewed integration report changed immediately before apply')
        need(preview_path.read_bytes() == candidate_raw, 'Reviewed preview changed immediately before apply')
        need(MATRIX.read_bytes() == before, 'Concurrent matrix edit detected; refusing apply')
        os.replace(temporary, MATRIX)
    print(json.dumps(dict(applied=True, backup=relative(backup),
                          matrix_sha256=sha(MATRIX), preview=relative(preview)), ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preview', action='store_true')
    mode.add_argument('--apply', action='store_true')
    parser.add_argument('--preview-dir', type=Path,
                        help='Required with --apply; preview directory to re-audit and apply')
    args = parser.parse_args()
    need(not args.apply or args.preview_dir is not None, '--apply requires --preview-dir')
    if args.preview:
        need(args.preview_dir is None, '--preview-dir is only valid with --apply')
        INTEGRATION.mkdir(parents=True, exist_ok=True)
        preview = INTEGRATION / ('preview_' + dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ_') + uuid.uuid4().hex[:8])
        preview.mkdir(parents=False, exist_ok=False)
        before, candidate_raw, report = build(preview)
        print(json.dumps(dict(preview=relative(preview), complete=True,
                              source_sha256=report['source_sha256'], changed=len(report['changed']),
                              candidate_sha256=report['candidate_sha256']), ensure_ascii=False, indent=2))
        return
    preview = args.preview_dir.resolve()
    need(preview.is_dir() and preview.parent.resolve() == INTEGRATION.resolve(),
         '--apply preview must be a dedicated directory under this integration folder')
    report = load(preview / 'integration_report.json')
    need(report.get('complete') is True, 'Preview is not marked complete')
    before, candidate_raw, rebuilt = build(preview)
    need(load(preview / 'integration_report.json') == report and rebuilt == report,
         'Reviewed preview report differs from freshly re-audited evidence')
    apply_preview(preview, before, candidate_raw, report)


if __name__ == '__main__':
    main()
