"""CPU-only integration preview for frozen v4 matrix completion.

Default requires all 31 tasks complete. --allow-partial-preview is review-only.
Preview writes only a fresh evidence directory, never the matrix or README.
--apply --preview-dir <reviewed directory> re-audits all raw evidence, checks the
source matrix SHA, creates an exclusive byte-for-byte backup, then replaces only
selected canonical rows and appends the distinct single-I62 r64 BaseRSI row.
No GPU evaluation, training, README rendering, or MMLU integration occurs here.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import datetime as dt
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import sys
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT / 'training/training_results.json'
RUNNER = HERE / 'complete_capabilities.py'
PLAN = HERE / 'frozen_plan_v4.json'
PLAN_SHA = '71807f9426fdccafafdd93d2b1ac2bfa068eb3b4e3f37fae1053e16c3f75c58d'
ORIGINAL_CANONICAL_ROWS_SHA = '434cfaf9c1beeb667cb8a53bd388f1654e9a7cb1969db589d3035bc42467ac8b'
EXTRA = 'SFT_BaseRSI_I62_r64'
KEYS = ('quick_arith_hold32', 'id20', 'math_l45_24', 'sud6h_24')
RESOURCE_DIR = ROOT / '.workbuddy/tmp/idrun/resource_measured/sft_basersi_I62_entry'
RESOURCE_MANIFEST = ROOT / 'training/evidence/2026-12-10/resource_runs/manifests/sft_basersi_I62_entry.json'
RESOURCE_PINS = {
    '.workbuddy/tmp/idrun/resource_measured/sft_basersi_I62_entry/resource_samples.csv': '6e78c89c4d96268210292ba7a0c60b8612298537bb1dbd5cb4118d4c7e2361f3',
    'training/evidence/2026-12-10/resource_runs/manifests/sft_basersi_I62_entry.json': 'a9377c24f1cde7fdfea4d54ad25a98ac54c4504d7670ed52ec9d7e70b4d12f46',
}
EXTRA_ROW_ID = 'matrix_completion_single_i62_r64_ae435a24053d'
LOCK_PATH = ROOT / 'training/matrix_apply_lock.py'
LOCK_SPEC = importlib.util.spec_from_file_location('training_matrix_apply_lock', LOCK_PATH)
LOCK_MODULE = importlib.util.module_from_spec(LOCK_SPEC)
LOCK_SPEC.loader.exec_module(LOCK_MODULE)


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def relative(path):
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def table_path(path):
    return Path(os.path.relpath(Path(path).resolve(), (ROOT / 'training').resolve())).as_posix()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8')


def create_or_equal(path, data):
    """Existing preview evidence is immutable; applying rechecks identical contents."""
    encoded = json_bytes(data)
    if path.exists():
        need(path.read_bytes() == encoded, f'Preview differs from recomputed evidence: {path}')
    else:
        with path.open('xb') as handle:
            handle.write(encoded)


def frozen_runner():
    need(sha(PLAN) == PLAN_SHA, 'Wrong frozen v4 plan')
    plan = load(PLAN)
    need(sha(RUNNER) == plan['source_sha256'][relative(RUNNER)], 'Frozen runner changed')
    spec = importlib.util.spec_from_file_location('completion_v4_integrator_audit', RUNNER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    need(module.check_frozen() == plan, 'Frozen contract mismatch')
    return module, plan


def independent_journal_audit(module, plan, task, output):
    """Second implementation of the critical raw-token/journal correspondence checks."""
    from tokenizers import Tokenizer
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    model = Path(plan['model'])
    raw = Tokenizer.from_file(str(model / 'tokenizer.json'))
    cfg = load(model / 'tokenizer_config.json')
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=['jinja2.ext.loopcontrols'])
    env.globals['raise_exception'] = lambda message: (_ for _ in ()).throw(ValueError(message))
    env.filters['tojson'] = lambda obj, **kw: json.dumps(obj, ensure_ascii=False, **kw)
    template = env.from_string((model / 'chat_template.jinja').read_text(encoding='utf-8'))
    def prompt_ids(prompt):
        rendered = template.render(messages=[{'role': 'user', 'content': prompt}],
                                   add_generation_prompt=True, enable_thinking=False)
        return tuple(raw.encode(rendered, add_special_tokens=False).ids)

    suite = task['suite']; spec = plan['inputs'][suite]; arms = ('base', task['arm'])
    journal_path = Path(output).parent / 'generations.jsonl'
    lines = journal_path.read_text(encoding='utf-8').splitlines()
    records = [json.loads(line) for line in lines]
    gens = [r for r in records if 'question' in r]
    sets = [r for r in records if 'set_complete' in r]
    need(len(records) == 2 * spec['n'] + 2 and len(gens) == 2 * spec['n'] and len(sets) == 2,
         'Independent journal record cardinality mismatch')
    paired = load(output)
    source = module.rows(ROOT / spec['path'])
    keyed = {}
    for rec in gens:
        key = (rec['arm'], tuple(rec['prompt_ids']))
        need(rec['arm'] in arms and rec['suite'] == suite and key not in keyed,
             'Independent journal arm/suite/key mismatch')
        keyed[key] = rec
        ids = rec['generated_ids']
        need(type(ids) is list and all(type(x) is int and 0 <= x < raw.get_vocab_size(with_added_tokens=True) for x in ids),
             'Independent raw token type/range mismatch')
        need(raw.decode(ids, skip_special_tokens=False) == rec['full_text'], 'Independent token decode mismatch')
        need(raw.token_to_id(cfg['eos_token']) not in ids, 'TorchEng should strip EOS from raw IDs')
        room = min(spec['max_new'], max(1, 8192 - len(rec['prompt_ids']) - 8))
        count = len(ids)
        need(rec['max_new'] == room and ((rec['finish'] == 'length' and count == room) or
             (rec['finish'] == 'stop' and count < room)), 'Independent finish/budget/count mismatch')
    for arm in arms:
        suite_record = paired['results'][arm][suite]['think_off']
        need(suite_record['total'] == len(suite_record['per']) == len(source), 'Independent paired count mismatch')
        for index, question in enumerate(source):
            ids = prompt_ids(question['prompt'])
            key = (arm, ids)
            need(key in keyed, 'Independent exact arm/prompt-ID match missing')
            raw_rec = keyed.pop(key)
            paired_rec = suite_record['per'][index]
            finish = ('length' if paired_rec.get('cut') else 'stop') if suite == 'sud6h_24' else paired_rec.get('finish')
            need(raw_rec['full_text'] == paired_rec['full_text'] and raw_rec['finish'] == finish,
                 'Independent raw/paired text or finish differs')
            if 'ntok' in paired_rec:
                need(paired_rec['ntok'] == len(raw_rec['generated_ids']), 'Independent token count differs')
        snapshot = [r for r in sets if r['arm'] == arm and r['set_complete'] == suite]
        need(len(snapshot) == 1 and snapshot[0]['record'] == suite_record,
             'Independent final set snapshot differs')
    need(not keyed, 'Independent journal has unmatched extra generations')
    return {'journal_sha256': sha(journal_path), 'independently_matched_prompts': 2 * spec['n'],
            'eos_stripped': True, 'finish_count_checked': True, 'set_snapshots_checked': True}


def audit_all(module, plan, allow_partial=False):
    """Run v4 require-complete, then repeat every raw paired+journal audit independently.

    No saved scores are accepted as a scoring source. The pinned CPU judge and
    tokenizer are shared with v4; all original texts, raw IDs and hashes are read
    again. GPU functions in the imported module are never called.
    """
    with contextlib.redirect_stdout(io.StringIO()):
        progress = module.verify(plan, require_complete=not allow_partial)
    reports, provenance = {}, {}
    for task in plan['tasks']:
        if task['id'] not in progress['completed']:
            continue
        folder = ROOT / progress['completed'][task['id']]['attempt']
        marker = load(folder / 'complete.json')
        need(marker['output_sha256'] == sha(folder / 'paired.json'), 'Completed output hash differs')
        need(marker['verified_sha256'] == sha(folder / 'verified.json'), 'Old verified hash differs')
        need(marker['plan_sha256'] in (PLAN_SHA, plan['adopted_prior_plan']['sha256']), 'Unknown completion plan')
        report = module.audit_pair(plan, task, folder / 'paired.json')
        need(report['scores'] == progress['completed'][task['id']]['scores'], 'Repeated raw audit differs')
        need(report['checkpoint_sha256'] == plan['checkpoints'][task['arm']]['sha256'], 'Checkpoint mismatch')
        independent = independent_journal_audit(module, plan, task, folder / 'paired.json')
        need(independent['journal_sha256'] == report['journal']['sha256'], 'Journal changed between independent audits')
        reports[task['id']] = report
        provenance[task['id']] = {
            'independent_journal_validation': independent,
            'attempt': relative(folder), 'complete_sha256': sha(folder / 'complete.json'),
            'verified_sha256': marker['verified_sha256'],
            'original_plan_sha256': marker['plan_sha256'], 'output_sha256': report['output_sha256'],
            'journal_sha256': report['journal']['sha256'],
        }
    need('torch' not in sys.modules, 'CPU integration unexpectedly imported torch')
    return reports, provenance, progress['pending']


def validate_mapping(matrix, plan):
    """Only protocol-relevant original mapping must match; unrelated appended rows may evolve."""
    need(matrix['schema'] == 'training-result-matrix-v1', 'Unknown matrix schema')
    canonical_bytes = json.dumps(matrix['rows'][:15], ensure_ascii=False, separators=(',', ':'), sort_keys=True).encode('utf-8')
    need(hashlib.sha256(canonical_bytes).hexdigest() == ORIGINAL_CANONICAL_ROWS_SHA, 'Original canonical row mapping/content changed; require separate review')
    need([x['key'] for x in matrix['dataset_keys']] == list(KEYS), 'Dataset key mapping changed')
    expected_pairs = [(a, m) for a in ('SFT', 'DPO', 'GRPO', 'GSPO', 'LUSPO') for m in ('MeZO', '反传', 'BaseRSI')]
    need([(r['algorithm'], r['method']) for r in matrix['rows'][:15]] == expected_pairs,
         'Original canonical order/objective-method mapping changed')
    need(not any(r.get('row_id') == EXTRA_ROW_ID or r.get('checkpoint_sha256') == plan['checkpoints'][EXTRA]['sha256']
                 for r in matrix['rows']), 'r64 I62 checkpoint row is already integrated')
    selected = {}
    for arm, checkpoint in plan['checkpoints'].items():
        if arm == EXTRA:
            continue
        algorithm, method = arm.split('_', 1)
        method = '反传' if method == 'backprop' else method
        index = expected_pairs.index((algorithm, method))
        row = matrix['rows'][index]
        need(row.get('lora_config') == checkpoint['matrix_lora_config'], f'Canonical LoRA mapping changed: {arm}')
        need(row.get('evidence') == checkpoint['matrix_evidence'], f'Canonical evidence mapping changed: {arm}')
        need(row['training_data']['path'] == checkpoint['training_data'], f'Canonical training data changed: {arm}')
        need(sha(ROOT / checkpoint['path']) == checkpoint['sha256'], f'Canonical checkpoint changed: {arm}')
        measured = plan['previously_measured_not_repeated'][arm]
        missing = {t['suite'] for t in plan['tasks'] if t['arm'] == arm}
        for key in KEYS:
            if key in measured:
                need(row['scores'][key] == measured[key], f'Previously measured score changed: {arm}/{key}')
            else:
                need(key in missing and row['scores'][key].get('after') is None and 'status' in row['scores'][key],
                     f'Expected original missing score changed: {arm}/{key}')
        selected[arm] = index
    return selected


def resources(plan, i62):
    checkpoint = plan['checkpoints'][EXTRA]
    need(sha(RESOURCE_DIR / 'adapter.npz') == checkpoint['sha256'], 'r64 checkpoint differs')
    need(sha(RESOURCE_DIR / 'adapter.meta.json') == checkpoint['metadata_sha256'], 'r64 metadata changed')
    need(sha(RESOURCE_DIR / 'resource_summary.json') == checkpoint['resource_summary_sha256'], 'r64 resource summary changed')
    for name, digest in RESOURCE_PINS.items():
        need(sha(ROOT / name) == digest, f'Resource source changed: {name}')
    meta, summary, manifest = load(RESOURCE_DIR / 'adapter.meta.json'), load(RESOURCE_DIR / 'resource_summary.json'), load(RESOURCE_MANIFEST)
    need((meta['rank'], meta['alpha'], meta['n_train'], meta['n_null'], meta['hooks']) == (64, 64, 62, 0, ['down']),
         'Resource metadata is not the single-I62 rank64 checkpoint')
    args = manifest['args']
    options = dict(zip(args[1::2], args[2::2]))
    for key, expected in {'--rank': '64', '--rounds': '2', '--w-null': '0', '--gen-new': '128',
                          '--max-context': '4096', '--seed': '0', '--steps': '1.5',
                          '--rank-metric': 'ridge', '--fit-dtype': 'float64', '--w-ctx': '0.25',
                          '--lam': '0.03,0.3,3', '--word': 'xiezhipeng-git'}.items():
        need(options[key] == expected, f'Resource command contract differs: {key}')
    need(options['--entry'] == meta['entry'], 'Manifest entry differs from checkpoint metadata')
    need(manifest['runName'] == summary['run_name'], 'Resource run name differs')
    need(manifest['runDir'].replace('$REPO', str(ROOT)).replace('\\', '/') == str(RESOURCE_DIR).replace('\\', '/'), 'Resource run directory differs')
    need(Path(options['--out'].replace('$REPO', str(ROOT))).resolve() == (RESOURCE_DIR / 'adapter.npz').resolve(), 'Manifest output checkpoint differs')
    need(sha(Path(options['--prompts'].replace('$REPO', str(ROOT)))) == plan['inputs']['i62']['sha256'], 'Training prompts differ from I62')
    need(summary['exit_code'] == 0 and Path(summary['samples_csv']).resolve() == (RESOURCE_DIR / 'resource_samples.csv').resolve(), 'Resource summary run failed or refers to another CSV')
    with (RESOURCE_DIR / 'resource_samples.csv').open(encoding='utf-8-sig', newline='') as handle:
        samples = list(csv.DictReader(handle))
    need(len(samples) == summary['samples'] == 311, 'Resource sample count differs')
    elapsed = [float(r['elapsed_s']) for r in samples]
    need(all(b > a for a, b in zip(elapsed, elapsed[1:])), 'Resource sampling times not increasing')
    matched = [r for r in samples if int(r['process_gpu_pids_matched']) > 0]
    need(bool(matched), 'No process-attributed GPU samples')
    def peak(key):
        return max(float(r[key]) for r in matched)
    for field, source in [('peak_process_gpu_dedicated_mib', 'process_gpu_dedicated_mib'),
                          ('peak_process_gpu_shared_mib', 'process_gpu_shared_mib'),
                          ('peak_process_working_set_gib', 'process_working_set_gib')]:
        need(math.isclose(peak(source), summary[field], rel_tol=0, abs_tol=1e-9), f'CSV/summary peak differs: {field}')
    wall = (dt.datetime.fromisoformat(summary['ended']) - dt.datetime.fromisoformat(summary['started'])).total_seconds()
    need(abs(wall - summary['monitored_wall_s']) < 0.1 and elapsed[-1] <= wall, 'Resource monitor duration differs')
    need(summary['monitored_wall_s'] == 464.0 and i62['scores']['base_wall_s'] == 137.6, 'I62 timing denominator changed')
    score = i62['scores']
    need((score['after'], score['after_stop'], score['after_truncated'], score['after_repetition'],
          score['after_normalized_full_answer_match']) == (62, 59, 3, 1, 0), 'I62 diagnostic contract changed')
    measured = {
        'gpu_dedicated_gib': peak('process_gpu_dedicated_mib') / 1024,
        'gpu_shared_gib': peak('process_gpu_shared_mib') / 1024,
        'ram_working_set_gib': peak('process_working_set_gib'),
        'cpu_cores': None, 'cpu_utilization_percent': None,
        'measurement': 'Maximum process-attributed CSV sample with matched GPU PID; monitor requested 1s polling, actual intervals vary; CPU not measured.',
        'source_csv': table_path(RESOURCE_DIR / 'resource_samples.csv'),
    }
    timing = {'wall_s': summary['monitored_wall_s'], 'inference_s': score['base_wall_s'],
              'ratio': round(summary['monitored_wall_s'] / score['base_wall_s'], 2),
              'note': '完整资源监控墙钟464.0s / 同hash checkpoint配对的fresh-base I62 62问单遍137.6s；HF BF16 batch1 think_off greedy max_new128。训练与评测为不同运行，包含监控/装载开销。'}
    need(timing['ratio'] == 3.37, 'Incorrect timing ratio')
    provenance = {relative(p): sha(p) for p in (RESOURCE_MANIFEST, RESOURCE_DIR / 'resource_summary.json',
                  RESOURCE_DIR / 'resource_samples.csv', RESOURCE_DIR / 'adapter.meta.json', RESOURCE_DIR / 'adapter.npz')}
    return measured, timing, provenance


def metric(report, evidence):
    scores = report['scores']
    result = {key: scores[key] for key in ('base', 'after', 'n', 'gained', 'lost')}
    result.update(role='E', evidence=table_path(evidence), checkpoint_sha256=report['checkpoint_sha256'],
                  note='Same-process fresh base + exact frozen checkpoint; strict full-text/token journal re-audit; developed set, not blind.')
    for key in ('base_solid', 'after_solid', 'base_truncated', 'after_truncated', 'base_repetition', 'after_repetition'):
        result[key] = scores[key]
    return result


def out_of_scope(matrix, selected):
    result = []; not_applicable = []
    for index, row in enumerate(matrix['rows']):
        if index in selected.values():
            continue
        if row.get('method') == 'BaseRSI' and row.get('algorithm') in ('DPO', 'GRPO', 'GSPO', 'LUSPO'):
            not_applicable.append({'row_1based': index + 1, 'algorithm': row['algorithm'], 'method': row['method'],
                                   'reason': 'Current BaseRSI regression implementation does not implement this DPO/RL training objective.'})
            continue
        missing = {key: row['scores'][key].get('status', '未测') for key in KEYS if row['scores'][key].get('after') is None}
        if missing:
            result.append({'row_1based': index + 1, 'algorithm': row['algorithm'], 'method': row['method'],
                           'lora_config': row.get('lora_config'), 'evidence': row.get('evidence'),
                           'missing_not_in_v4_scope': missing})
    return result, not_applicable


def compose(matrix, plan, reports, provenance, preview):
    selected = validate_mapping(matrix, plan)
    candidate = copy.deepcopy(matrix)
    artifacts = {}
    changed = []
    unsupported_indices = set()
    for index, row in enumerate(candidate['rows'][:15]):
        if row['method'] == 'BaseRSI' and row['algorithm'] in ('DPO', 'GRPO', 'GSPO', 'LUSPO'):
            need(all(v.get('after') is None for v in row['scores'].values()), 'Unsupported BaseRSI row has scores; refuse automatic semantic rewrite')
            row['scores'] = {key: {'status': '不适用'} for key in KEYS}
            row['training_effect'] = '不适用：当前BaseRSI回归器不支持DPO/RL目标；没有完成对应训练实验。'
            row['status'] = row['training_effect']
            row['display_status'] = row['training_effect'] + ' 四固定能力列不适用，不是实测成绩或未完成的同算法实验。'
            unsupported_indices.add(index)
            changed.append({'row_1based': index + 1, 'arm': row['algorithm'] + '_BaseRSI', 'action': 'unsupported_semantic_correction_no_scores'})
    labels = dict(zip(KEYS, ('hold32', 'ID20', 'MATH L4-L5', '6x6高难数独')))
    for arm, index in selected.items():
        task_reports = {t['suite']: reports[t['id']] for t in plan['tasks'] if t['arm'] == arm and t['id'] in reports}
        if not task_reports:
            continue
        row = candidate['rows'][index]
        evidence = preview / (arm + '.json')
        artifact = {'plan_sha256': PLAN_SHA, 'checkpoint': plan['checkpoints'][arm],
                    'previous_evidence': matrix['rows'][index]['evidence'], 'reports': task_reports,
                    'task_provenance': {r['task']['id']: provenance[r['task']['id']] for r in task_reports.values()}}
        artifacts[evidence.name] = artifact
        for key, report in task_reports.items():
            need(row['scores'][key].get('after') is None, 'Refuse to overwrite an existing score')
            row['scores'][key] = metric(report, evidence)
        measured = [f"{labels[key]} {row['scores'][key]['after']}/{row['scores'][key]['n']}" for key in KEYS if row['scores'][key].get('after') is not None]
        still_missing = [labels[key] for key in KEYS if row['scores'][key].get('after') is None]
        status = '；'.join(measured) + ('；未测：' + '、'.join(still_missing) if still_missing else '；四固定能力key均已评测')
        status += '。严格配对补测；非盲测；低分/地板不能证明无害。'
        row['status'] = status
        row['display_status'] = row.get('training_effect', '') + ' ' + status
        row['prior_evidence'] = row['evidence']
        row['evidence'] = table_path(evidence)
        row['checkpoint_sha256'] = plan['checkpoints'][arm]['sha256']
        changed.append({'row_1based': index + 1, 'arm': arm, 'filled': list(task_reports)})
    extra_tasks = [t for t in plan['tasks'] if t['arm'] == EXTRA]
    if all(t['id'] in reports for t in extra_tasks):
        extra_reports = {t['suite']: reports[t['id']] for t in extra_tasks}
        measured_resources, timing, resource_provenance = resources(plan, extra_reports['i62'])
        evidence = preview / (EXTRA + '.json')
        artifacts[evidence.name] = {'plan_sha256': PLAN_SHA, 'checkpoint': plan['checkpoints'][EXTRA],
                                  'reports': extra_reports, 'resource_provenance': resource_provenance,
                                  'task_provenance': {t['id']: provenance[t['id']] for t in extra_tasks}}
        row = {'row_id': EXTRA_ROW_ID, 'algorithm': 'SFT', 'method': 'BaseRSI',
               'model': 'Qwen3.5-0.8B / HF / BF16',
               'lora_config': 'r64 / α64; 24层mlp.down_proj; ridge float64; 2 rounds; gamma1.5; single I62, n_null0',
               'checkpoint_sha256': plan['checkpoints'][EXTRA]['sha256'],
               'training_data': {'name': 'I62身份监督答案集', 'count': '62 identity questions; n_null=0',
                                 'path': table_path(ROOT / plan['inputs']['i62']['path']),
                                 'origin': '归档I62与该run实际输入逐字节同hash；entry+target词监督；独立单I62 r64 checkpoint。'},
               'training_effect': 'I62全62问自由生成：目标串62/62；stop59/62，截断3/62，复读1/62；完整答案归一化匹配0/62。目标串命中不等于完整事实正确。',
               'scores': {key: metric(extra_reports[key], evidence) for key in KEYS},
               'time': timing, 'resources': measured_resources, 'context_length': '4096（训练）；8192（补测）',
               'status': '独立单I62 r64实测；四固定key严格配对；历史I62+null32 r16混源行保留；非盲测。',
               'display_status': '单I62 r64：目标串62/62，59stop/3length/1repeat；全文精确0/62。四固定key均已评测；不同checkpoint读数不混用。',
               'evidence': table_path(evidence)}
        candidate['rows'].append(row)
        changed.append({'row_1based': len(candidate['rows']), 'arm': EXTRA, 'action': 'append_distinct_checkpoint'})
    # Prove all unselected existing rows and all top-level data outside rows are unchanged.
    for index, original in enumerate(matrix['rows']):
        if index not in selected.values() and index not in unsupported_indices:
            need(candidate['rows'][index] == original, f'Historical/unselected row modified: {index + 1}')
        elif index in unsupported_indices:
            need(candidate['rows'][index]['evidence'] == original['evidence'], 'Unsupported-row evidence changed')
    need({k: v for k, v in candidate.items() if k != 'rows'} == {k: v for k, v in matrix.items() if k != 'rows'}, 'Unrelated top-level data modified')
    spec = importlib.util.spec_from_file_location('matrix_renderer_validation', ROOT / 'training/render_training_results.py')
    renderer = importlib.util.module_from_spec(spec); spec.loader.exec_module(renderer)
    renderer.validate_data(candidate)
    return candidate, artifacts, changed, out_of_scope(matrix, selected)


def check_apply_evidence(plan, provenance, artifacts, preview, candidate, report):
    need(sha(PLAN) == PLAN_SHA, 'Frozen plan changed before matrix replacement')
    need(sha(RUNNER) == report['runner_sha256'], 'Frozen runner changed before matrix replacement')
    for rel_path, digest in {**plan['source_sha256'], **plan['prior_evidence_sha256']}.items():
        need(sha(ROOT / rel_path) == digest, f'Frozen source/evidence changed before matrix replacement: {rel_path}')
    for entry in (*plan['checkpoints'].values(), *plan['inputs'].values()):
        need(sha(ROOT / entry['path']) == entry['sha256'],
             f'Frozen checkpoint/input changed before matrix replacement: {entry["path"]}')
    for task_id, item in provenance.items():
        attempt = ROOT / item['attempt']
        for filename, field in (('complete.json', 'complete_sha256'),
                                ('verified.json', 'verified_sha256'),
                                ('paired.json', 'output_sha256'),
                                ('generations.jsonl', 'journal_sha256')):
            need(sha(attempt / filename) == item[field],
                 f'Historical attempt evidence changed before replacement: {task_id}/{filename}')
    resource_artifact = artifacts.get(EXTRA + '.json')
    need(resource_artifact is not None, 'Complete preview lacks the dedicated I62 resource artifact')
    resource_manifest = resource_artifact.get('resource_provenance', {})
    need(resource_manifest, 'Complete preview lacks resource evidence hashes')
    for rel_path, digest in resource_manifest.items():
        need(sha(ROOT / rel_path) == digest, f'Resource evidence changed before matrix replacement: {rel_path}')
    for name, value in artifacts.items():
        path = preview / name
        need(path.is_file() and path.read_bytes() == json_bytes(value),
             f'Reviewed evidence artifact changed before matrix replacement: {name}')
    need((preview / 'new_training_results.json').read_bytes() == json_bytes(candidate),
         'Reviewed matrix preview changed before replacement')
    need((preview / 'integration_report.json').read_bytes() == json_bytes(report),
         'Reviewed integration report changed before replacement')


def apply_preview(preview, source_bytes, candidate, plan, provenance, artifacts, report):
    expected_lock_sha256 = report['matrix_lock_sha256']
    need(sha(LOCK_PATH) == expected_lock_sha256, 'Matrix apply-lock helper changed since preview')
    need(sha(SOURCE) == hashlib.sha256(source_bytes).hexdigest(), 'Matrix changed since preview recomputation')
    backup = HERE / ('matrix_backup_' + dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ_') + uuid.uuid4().hex[:8] + '.json')
    with backup.open('xb') as handle:
        handle.write(source_bytes)
        handle.flush(); os.fsync(handle.fileno())
    need(backup.read_bytes() == source_bytes, 'Backup verification failed')
    temporary = SOURCE.with_name('.training_results.integration_' + uuid.uuid4().hex + '.tmp')
    with temporary.open('xb') as handle:
        handle.write(json_bytes(candidate)); handle.flush(); os.fsync(handle.fileno())
    with LOCK_MODULE.matrix_apply_lock(SOURCE):
        need(sha(LOCK_PATH) == expected_lock_sha256, 'Matrix apply-lock helper changed before atomic replace')
        check_apply_evidence(plan, provenance, artifacts, preview, candidate, report)
        need(SOURCE.read_bytes() == source_bytes, 'Concurrent matrix edit detected; backup and temp preserved, apply refused')
        os.replace(temporary, SOURCE)
    print(json.dumps({'applied': True, 'backup': relative(backup), 'source_sha256': sha(SOURCE), 'preview': relative(preview)}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true', help='Apply an existing reviewed full preview after repeated CPU verification')
    parser.add_argument('--preview-dir', type=Path, help='Fresh preview destination, or existing reviewed preview with --apply')
    parser.add_argument('--allow-partial-preview', action='store_true', help='Review-only partial preview; never permits --apply')
    args = parser.parse_args()
    need(not (args.apply and args.allow_partial_preview), '--apply requires all 31 tasks; partial mode cannot apply')
    need(not args.apply or args.preview_dir is not None, '--apply requires --preview-dir naming a reviewed preview')
    source_bytes = SOURCE.read_bytes(); matrix = json.loads(source_bytes.decode('utf-8-sig'))
    module, plan = frozen_runner()
    validate_mapping(matrix, plan)
    reports, provenance, pending = audit_all(module, plan, args.allow_partial_preview)
    # Resource provenance is checked even while the four new capability tasks are pending.
    if EXTRA + '__i62' in reports:
        resources(plan, reports[EXTRA + '__i62'])
    preview = (args.preview_dir.resolve() if args.preview_dir else HERE / ('preview_' + dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ_') + uuid.uuid4().hex[:8]))
    need(preview != HERE and preview.is_relative_to(HERE), 'Preview must be a dedicated directory under matrix-completion')
    if args.apply:
        original_report = load(preview / 'integration_report.json')
        need(original_report['source_sha256'] == hashlib.sha256(source_bytes).hexdigest(), 'Matrix changed since reviewed preview')
        need(not original_report['pending'] and not pending, 'Reviewed preview is incomplete')
        need(original_report['integrator_sha256'] == sha(__file__), 'Integrator changed since reviewed preview')
        need(original_report['runner_sha256'] == sha(RUNNER), 'Frozen runner changed since reviewed preview')
        need(original_report['matrix_lock_sha256'] == sha(LOCK_PATH), 'Matrix apply-lock helper changed since reviewed preview')
    else:
        preview.mkdir(parents=False, exist_ok=False)
    candidate, artifacts, changes, scope_gaps = compose(matrix, plan, reports, provenance, preview)
    gaps, not_applicable = scope_gaps
    report = {'source_sha256': hashlib.sha256(source_bytes).hexdigest(), 'plan_sha256': PLAN_SHA,
              'runner_sha256': sha(RUNNER), 'integrator_sha256': sha(__file__),
              'matrix_lock_sha256': sha(LOCK_PATH),
              'complete': not pending, 'pending': pending,
              'changes': changes, 'untouched_out_of_scope_gaps': gaps, 'unsupported_base_rsi_not_applicable': not_applicable,
              'independent_raw_audits': provenance, 'new_json': relative(preview / 'new_training_results.json'),
              'scope': 'Fill only frozen canonical missing scores; append independent r64 I62 BaseRSI; historical r16 and MMLU untouched.'}
    for name, value in artifacts.items():
        create_or_equal(preview / name, value)
    create_or_equal(preview / 'new_training_results.json', candidate)
    create_or_equal(preview / 'integration_report.json', report)
    need('torch' not in sys.modules, 'CPU integration unexpectedly imported torch')
    if args.apply:
        apply_preview(preview, source_bytes, candidate, plan, provenance, artifacts, report)
    else:
        print(json.dumps({'preview': relative(preview), 'complete': not pending, 'verified_tasks': len(reports),
                          'pending_tasks': len(pending), 'changes': changes, 'untouched_out_of_scope_gaps': gaps,
                          'unsupported_base_rsi_not_applicable': not_applicable,
                          'apply_command': f'python {relative(Path(__file__))} --apply --preview-dir {relative(preview)}' if not pending else None}, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
