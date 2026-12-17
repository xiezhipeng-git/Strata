"""Missing-only 0.8B paired evaluation. Default/--prepare/--verify are CPU-only.

--run runs one fresh base + one existing adapter for each arm/suite in sequential
subprocesses. Completed verified tasks are skipped; failed/partial attempts remain
untouched. No training, checkpoint/data modifications, matrix or README writes.
"""
from __future__ import annotations
import argparse
import contextlib
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid
import re
import functools
import importlib.metadata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PLAN = HERE / 'frozen_plan_v4.json'
PRIOR_PLAN = HERE / 'frozen_plan_v3.json'
PRIOR_PLAN_HASH = 'adb6fac0625a83b38e140246109515d455fce30ebcea34ce6418689e3fbeb297'
TOKENIZER_FILES = ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja', 'vocab.json', 'merges.txt')
DEPENDENCIES = ('transformers', 'tokenizers', 'jinja2', 'torch', 'numpy')
MATRIX = ROOT / 'training/training_results.json'
MODEL = Path('D:/Users/Admin/.cache/modelscope/models/Qwen/Qwen3___5-0___8B')
CAP_DATA = ROOT / 'training/evidence/2026-12-13-matrix-audit/eval_data'
FIXED_KEYS = ('quick_arith_hold32', 'id20', 'math_l45_24', 'sud6h_24')
SUITES = {
    'quick_arith_hold32': dict(path='training/evidence/2026-12-11-algorithms/data_v3_complete4/hold.jsonl', n=32, max_new=128, kind='hit', target=None),
    'id20': dict(path=str((CAP_DATA / 'id20.jsonl').relative_to(ROOT)), n=20, max_new=128, kind='hit', target=None),
    'math_l45_24': dict(path=str((CAP_DATA / 'math_l45_24.jsonl').relative_to(ROOT)), n=24, max_new=1024, kind='hit', target=None),
    'sud6h_24': dict(path=str((CAP_DATA / 'sud6h_24.jsonl').relative_to(ROOT)), n=24, max_new=4096, kind='sudoku', target=None),
    'i62': dict(path='training/evidence/2026-12-11/data/identity62_en.jsonl', n=62, max_new=128, kind='hit', target='xiezhipeng-git'),
}
CANONICAL = {
    'SFT_MeZO': 'training/evidence/2026-12-11/mezo_exact_head32/adapter.npz',
    'SFT_backprop': 'training/evidence/2026-12-11/backprop_r4_alltoken/adapter.pt',
    'DPO_MeZO': 'training/evidence/2026-12-12-tuning/runs/mezo_dpo/adapter.npz',
    'DPO_backprop': 'training/evidence/2026-12-11-algorithms/runs_v3_complete4/backward_dpo/adapter.pt',
    'GRPO_MeZO': 'training/evidence/2026-12-11-algorithms/runs_v3_complete4/mezo_grpo/adapter.npz',
    'GRPO_backprop': 'training/evidence/2026-12-11-algorithms/runs_v3_complete4/backward_grpo/adapter.pt',
    'GSPO_MeZO': 'training/evidence/2026-12-11-algorithms/runs_v3_complete4/mezo_gspo/adapter.npz',
    'GSPO_backprop': 'training/evidence/2026-12-11-algorithms/runs_v3_complete4/backward_gspo/adapter.pt',
    'LUSPO_MeZO': 'training/evidence/2026-12-11-algorithms/runs_v3_complete4/mezo_luspo/adapter.npz',
    'LUSPO_backprop': 'training/evidence/2026-12-11-algorithms/runs_v3_complete4/backward_luspo/adapter.pt',
}
EXTRA = 'SFT_BaseRSI_I62_r64'
EXTRA_DIR = ROOT / '.workbuddy/tmp/idrun/resource_measured/sft_basersi_I62_entry'
EXTRA_HASH = 'ae435a24053dc65042215da5c8c71991b4e5911058e7eb4ea634a5259da1b8ef'
SOURCE_FILES = (
    'training/eval_unified.py', 'training/evidence/eval_retained.py',
    'training/common/evalgen.py', 'training/bench/torcheng.py',
    'training/bench/math_extract.py', 'training/bind.py', 'training/lora.py',
    'training/mezo/torch_mezo.py',
    'training/common/chat.py', 'training/bench/_eval_hard.py',
    'training/bench/identity_score.py',
    'training/evidence/2026-12-13-matrix-audit/verify_capabilities.py',
    'training/evidence/2026-12-14-matrix-completion/complete_capabilities.py',
)


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8-sig').splitlines() if s.strip()]


def relative(path):
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def create_json(path, obj):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write('\n')


def answer_content(text):
    """Only text outside balanced think sections; any unclosed/reopened think is invalid."""
    pieces, depth, start = [], 0, 0
    for match in re.finditer(r'</?think>', text, flags=re.I):
        if match.group(0).lower() == '<think>':
            if depth == 0:
                pieces.append(text[start:match.start()])
            depth += 1
        else:
            # One leading unmatched close is allowed for open-template generations.
            if depth:
                depth -= 1
            if depth == 0:
                start = match.end()
    if depth:
        return ''
    pieces.append(text[start:])
    return ''.join(pieces)


@functools.lru_cache(maxsize=1)
def cpu_tokenizer():
    need('torch' not in sys.modules, 'CPU tokenizer validation must not run in a GPU worker')
    from tokenizers import Tokenizer
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    raw = Tokenizer.from_file(str(MODEL / 'tokenizer.json'))
    cfg = load(MODEL / 'tokenizer_config.json')
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                      extensions=['jinja2.ext.loopcontrols'])
    def fail(message):
        raise ValueError(message)
    env.globals['raise_exception'] = fail
    env.filters['tojson'] = lambda obj, **kw: json.dumps(obj, ensure_ascii=False, **kw)
    template = env.from_string((MODEL / 'chat_template.jinja').read_text(encoding='utf-8'))
    class IndependentTokenizer:
        eos_token_id = raw.token_to_id(cfg['eos_token'])
        def __len__(self):
            return raw.get_vocab_size(with_added_tokens=True)
        def decode(self, ids, skip_special_tokens=False):
            return raw.decode(ids, skip_special_tokens=skip_special_tokens)
        def prompt_ids(self, prompt):
            rendered = template.render(messages=[{'role': 'user', 'content': prompt}],
                                       add_generation_prompt=True, enable_thinking=False)
            return tuple(raw.encode(rendered, add_special_tokens=False).ids)
    need('torch' not in sys.modules, 'CPU tokenizer unexpectedly imported torch')
    return IndependentTokenizer()


def render_ids(tokenizer, prompt):
    return tokenizer.prompt_ids(prompt)


def judges():
    # Existing verifier imports math_extract only: no torch, model, or GPU.
    source = ROOT / 'training/evidence/2026-12-13-matrix-audit/verify_capabilities.py'
    spec = importlib.util.spec_from_file_location('matrix_existing_strict_judges', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.path.insert(0, str(ROOT / 'training'))
    from common import evalgen
    module.degenerate = evalgen.degenerate
    module.content = answer_content
    return module


def make_plan():
    matrix = load(MATRIX)
    canonical = matrix['rows'][:15]
    need(len(canonical) == 15 and len({(r['algorithm'], r['method']) for r in canonical}) == 15,
         'Canonical 15 rows are not unique')
    evidence = ROOT / 'training/evidence'
    i62 = load(evidence / '2026-12-13-i62-complete/manifest.json')
    v3 = load(evidence / '2026-12-11-algorithms/v3_final_report.json')
    tuned = load(evidence / '2026-12-12-tuning/verified.json')
    checkpoints, tasks, measured = {}, [], {}
    for key, path in CANONICAL.items():
        algo, method = key.split('_', 1)
        method_label = '反传' if method == 'backprop' else method
        row = next(r for r in canonical if (r['algorithm'], r['method']) == (algo, method_label))
        if algo == 'SFT':
            prior_key = 'mezo_i62' if method == 'MeZO' else 'backprop_i62'
            expected_hash = i62['checkpoints'][prior_key]['sha256']
            missing = ['sud6h_24']
        elif key == 'DPO_MeZO':
            expected_hash = tuned['resources']['mezo_dpo']['adapter_sha256']
            missing = ['id20', 'math_l45_24', 'sud6h_24']
        else:
            prior_key = ('mezo' if method == 'MeZO' else 'backward') + '_' + algo.lower()
            expected_hash = v3['resources'][prior_key]['adapter_sha256']
            missing = ['id20', 'math_l45_24', 'sud6h_24']
        actual_missing = [s for s in FIXED_KEYS if row['scores'][s].get('after') is None]
        need(actual_missing == missing, f'Canonical missing-suite mapping changed: {key}: {actual_missing}')
        need(sha(ROOT / path) == expected_hash, f'Canonical checkpoint hash mismatch: {key}')
        checkpoints[key] = dict(path=path, sha256=expected_hash, rank=4, alpha=8,
                                targets='auto', matrix_evidence=row['evidence'],
                                training_data=row['training_data']['path'],
                                matrix_lora_config=row['lora_config'])
        measured[key] = {s: row['scores'][s] for s in FIXED_KEYS if s not in missing}
        tasks.extend(dict(id=f'{key}__{s}', arm=key, suite=s) for s in missing)
    meta = load(EXTRA_DIR / 'adapter.meta.json')
    need(sha(EXTRA_DIR / 'adapter.npz') == EXTRA_HASH, 'Single-I62 BaseRSI checkpoint hash mismatch')
    need((meta['rank'], meta['alpha'], meta['n_train'], meta['n_null']) == (64, 64.0, 62, 0),
         'Single-I62 BaseRSI metadata changed')
    need(meta['hooks'] == ['down'] and meta['w_null'] == 0, 'Unexpected BaseRSI projections/null data')
    resource = load(EXTRA_DIR / 'resource_summary.json')
    need(resource['exit_code'] == 0 and '--null-prompts' not in resource['command'], 'BaseRSI training provenance mismatch')
    checkpoints[EXTRA] = dict(path=relative(EXTRA_DIR / 'adapter.npz'), sha256=EXTRA_HASH,
                             rank=64, alpha=64, targets='mlp.down_proj',
                             training_data=SUITES['i62']['path'], n_train=62, n_null=0,
                             note='Independent single-I62 checkpoint, NOT the historical r16 I62+null32 row. Future separate result row only.',
                             metadata_sha256=sha(EXTRA_DIR / 'adapter.meta.json'),
                             resource_summary_sha256=sha(EXTRA_DIR / 'resource_summary.json'))
    tasks.extend(dict(id=f'{EXTRA}__{s}', arm=EXTRA, suite=s) for s in (*FIXED_KEYS, 'i62'))
    inputs = {}
    for s, spec in SUITES.items():
        path = ROOT / spec['path']
        data = rows(path)
        need(len(data) == spec['n'] and len({r['prompt'] for r in data}) == spec['n'], f'Bad input count: {s}')
        need(all('answer' in r for r in data), f'Missing gold answers: {s}')
        inputs[s] = {**spec, 'path': relative(path), 'sha256': sha(path)}
    # Verify the I62 file exactly matches the actual old BaseRSI training input.
    need(sha(EXTRA_DIR.parents[1] / 'identity62_en.jsonl') == inputs['i62']['sha256'],
         'BaseRSI original I62 input differs from archived evaluation input')
    n = sum(inputs[t['suite']]['n'] for t in tasks)
    need(len(tasks) == 31 and n == 754, 'Unexpected task coverage')
    need(sha(PRIOR_PLAN) == PRIOR_PLAN_HASH, 'Original v3 plan changed')
    return dict(schema='matrix-capability-completion-v4',
                adopted_prior_plan=dict(path=relative(PRIOR_PLAN), sha256=PRIOR_PLAN_HASH),
                tokenizer_sha256={name: sha(MODEL / name) for name in TOKENIZER_FILES},
                dependency_versions={name: importlib.metadata.version(name) for name in DEPENDENCIES},
                journal_protocol='Match (arm,prompt_ids); CPU tokenizer decodes generated_ids exactly; EOS token is removed by TorchEng; finish is journal evidence, not inferred from absent EOS.',
                purpose='Evaluation only: 26 missing canonical pairs + 4 capabilities and I62 train generation for separate r64 single-I62 BaseRSI.',
                model=str(MODEL), model_config_sha256=sha(MODEL / 'config.json'),
                matrix_provenance_sha256=sha(MATRIX),
                checkpoints=checkpoints, inputs=inputs, tasks=tasks,
                previously_measured_not_repeated=measured,
                protocol=dict(backend='torch', model_backend='hf', dtype='bfloat16', device='cuda',
                              channels=['think_off'], decode='greedy T=0, torch generate (HF)',
                              batch=1, max_context=8192, fresh_base_per_task=True),
                generation_counts=dict(tasks=31, fixed_capability_pairs=30, train_generation_pairs=1,
                                       adapter_question_outputs=692, paired_base_question_outputs=692,
                                       total_question_outputs=1384, adopted_question_outputs=124, newly_launched_tasks=30,
                                       canonical_adapter_outputs=592, extra_basersi_new_adapter_outputs=100,
                                       note='Full coverage counts include 124 original v3 I62 outputs adopted without regeneration. Remaining 30 tasks need 1384 new outputs (692 base + 692 adapter). No runtime estimate.'),
                source_sha256={f: sha(ROOT / f) for f in SOURCE_FILES},
                prior_evidence_sha256={relative(p): sha(p) for p in
                    (evidence / '2026-12-13-i62-complete/manifest.json',
                     evidence / '2026-12-11-algorithms/v3_final_report.json',
                     evidence / '2026-12-12-tuning/verified.json')},
                limits=['Existing developed sets; not blind.', 'Floor scores cannot establish harmlessness.',
                        'I62 target-string hit is not full-answer factual correctness.',
                        'Old r16 mixed-source BaseRSI results must not be relabeled with the r64 checkpoint.',
                        'No matrix, README, old evidence, checkpoint or training data is written.'])


def prepare():
    candidate = make_plan()
    if PLAN.exists():
        need(load(PLAN) == candidate, 'Frozen plan differs; preserve it and create a separately reviewed plan, never overwrite.')
    else:
        create_json(PLAN, candidate)
    need('torch' not in sys.modules, 'CPU-only preparation unexpectedly imported torch')
    print('PREPARED: 31 isolated tasks; 754 adapter + 754 fresh-base outputs = 1508; no GPU/model loaded.', flush=True)
    return candidate


def check_frozen():
    plan = load(PLAN)
    need(sha(MODEL / 'config.json') == plan['model_config_sha256'], 'Model config changed')
    need(sha(PRIOR_PLAN) == plan['adopted_prior_plan']['sha256'], 'Prior plan changed')
    for name, digest in plan['tokenizer_sha256'].items():
        need(sha(MODEL / name) == digest, f'Tokenizer changed: {name}')
    for name, version in plan['dependency_versions'].items():
        need(importlib.metadata.version(name) == version, f'Dependency changed: {name}')
    for path, digest in {**plan['source_sha256'], **plan['prior_evidence_sha256']}.items():
        need(sha(ROOT / path) == digest, f'Frozen source/evidence changed: {path}')
    for entry in (*plan['checkpoints'].values(), *plan['inputs'].values()):
        need(sha(ROOT / entry['path']) == entry['sha256'], f'Frozen checkpoint/input changed: {entry["path"]}')
    return plan


def judge_row(rec, source, suite, strict):
    if suite == 'quick_arith_hold32':
        need(rec['prompt'] == source['prompt'] and rec.get('answer') == source['answer'], 'Hold32 prompt/gold mismatch')
        need(isinstance(rec.get('full_text'), str), 'Hold32 full text missing')
        content = strict.content(rec['full_text'])
        hit = bool(strict.answer_hit(content, str(source['answer']), require_marker=True))
        truncated = rec.get('finish') == 'length'
        return dict(hit=hit, solid=bool(hit and not truncated and not rec.get('degenerate')),
                    truncated=truncated, prompt=source['prompt'], full_text=rec['full_text'])
    if suite != 'i62':
        return strict.hit_for_full_text(rec, source, suite)
    need(rec['prompt'] == source['prompt'] and rec['answer'] == 'xiezhipeng-git', 'I62 prompt/target mismatch')
    need(isinstance(rec.get('full_text'), str), 'I62 full generated text missing')
    content = strict.content(rec['full_text'])
    hit = 'xiezhipeng-git' in ' '.join(content.split()).lower()
    return dict(hit=hit, solid=bool(hit and rec.get('finish') == 'stop' and not rec.get('degenerate')),
                truncated=rec.get('finish') == 'length', repetition=bool(rec.get('degenerate')),
                normalized_full_answer_match=' '.join(content.split()).lower() == ' '.join(source['answer'].split()).lower(),
                prompt=source['prompt'], full_text=rec['full_text'])


def audit_journal(plan, task, output, out):
    """Independent CPU tokenizer audit; never use generation call order as source index."""
    path = output.parent / 'generations.jsonl'
    entries = rows(path)
    questions = [r for r in entries if 'question' in r]
    completed = [r for r in entries if 'set_complete' in r]
    suite = task['suite']; spec = plan['inputs'][suite]
    expected_arms = ('base', task['arm'])
    need(len(entries) == len(questions) + len(completed) == 2 * spec['n'] + 2
         and len(completed) == 2, 'Journal generation/set count mismatch')
    tok = cpu_tokenizer()
    by_key = {}
    for rec in questions:
        need(rec['arm'] in expected_arms and rec['suite'] == suite, 'Journal arm/suite mismatch')
        need(rec['finish'] in ('stop', 'length'), 'Unknown journal finish')
        need(type(rec['generated_ids']) is list and all(type(x) is int for x in rec['generated_ids']), 'Invalid token IDs')
        need(all(0 <= x < len(tok) for x in rec['generated_ids']), 'Token ID outside vocabulary')
        key = (rec['arm'], tuple(rec['prompt_ids']))
        need(key not in by_key, 'Duplicate journal arm/prompt_ids')
        by_key[key] = rec
        room = min(spec['max_new'], max(1, 8192 - len(rec['prompt_ids']) - 8))
        need(rec['max_new'] == room, 'Journal max_new differs from prompt/context budget')
        count = len(rec['generated_ids'])
        need((rec['finish'] == 'length' and count == room) or
             (rec['finish'] == 'stop' and count < room), 'Token count/finish mismatch')
        need(tok.eos_token_id not in rec['generated_ids'], 'Journal must contain EOS-stripped raw tokens')
        need(tok.decode(rec['generated_ids'], skip_special_tokens=False) == rec['full_text'], 'Decoded tokens differ from journal full_text')
    source = rows(ROOT / spec['path'])
    for arm in expected_arms:
        records = out['results'][arm][suite]['think_off']['per']
        for gold, rec in zip(source, records):
            key = (arm, render_ids(tok, gold['prompt']))
            need(key in by_key, 'Missing exact rendered prompt_ids/arm journal match')
            raw = by_key.pop(key)
            need(raw['full_text'] == rec['full_text'], 'Journal/paired full_text differs')
            finish = ('length' if rec.get('cut') else 'stop') if suite == 'sud6h_24' else rec.get('finish')
            need(raw['finish'] == finish, 'Journal/paired finish differs')
            if 'ntok' in rec:
                need(rec['ntok'] == len(raw['generated_ids']), 'Journal/paired token count differs')
        sets = [r for r in completed if r['arm'] == arm and r['set_complete'] == suite]
        need(len(sets) == 1 and sets[0]['record'] == out['results'][arm][suite]['think_off'], 'Journal set snapshot differs')
    need(not by_key, 'Unmatched journal generations')
    return dict(path=relative(path), sha256=sha(path), questions=len(questions), sets=2,
                matching='exact (arm,prompt_ids), not generation call ordinal',
                eos='TorchEng removes the final EOS before journaling; finish is recorded separately')


def audit_pair(plan, task, output):
    out = load(output)
    cp = plan['checkpoints'][task['arm']]
    suite = task['suite']
    spec = plan['inputs'][suite]
    protocol = out['protocol']
    need(protocol['backend'] == 'torch' and protocol['channels'] == ['think_off'], 'Wrong backend/channel')
    need(protocol['sets'] == [suite] and protocol['max_context'] == 8192, 'Wrong suites/context')
    need(protocol['budgets'][suite]['think_off'] == spec['max_new'], 'Wrong generation budget')
    need(protocol['decode'] == plan['protocol']['decode'], 'Wrong decoding protocol')
    torch_meta = out['torch']
    need(torch_meta['backend'] == 'hf' and torch_meta['dtype'] == 'bfloat16', 'Wrong HF dtype/backend')
    need(torch_meta['rank'] == cp['rank'] and torch_meta['alpha'] == cp['alpha'], 'Wrong adapter rank/alpha')
    need(Path(torch_meta['model']).resolve() == MODEL.resolve(), 'Wrong model path')
    need(set(out['results']) == {'base', task['arm']}, 'Incomplete/extra arms')
    need(set(out['arms']) == {task['arm']}, 'Wrong adapter map')
    need(Path(out['arms'][task['arm']]['src']).resolve() == (ROOT / cp['path']).resolve(), 'Wrong checkpoint source')
    source = rows(ROOT / spec['path'])
    strict = judges()
    judged = {}
    for arm in ('base', task['arm']):
        need(set(out['results'][arm]) - {'_wall_s'} == {suite}, 'Unexpected/missing evaluation suite')
        record = out['results'][arm][suite]['think_off']
        need(record['total'] == len(record['per']) == len(source) == spec['n'], 'Incomplete generated answers')
        judged[arm] = []
        for r, gold in zip(record['per'], source):
            item = judge_row(r, gold, suite, strict)
            item['repetition'] = strict.degenerate(strict.content(r['full_text']))
            item['finish'] = ('length' if r.get('cut') else 'stop') if suite == 'sud6h_24' else r.get('finish')
            item['solid'] = bool(item['hit'] and not item['truncated'] and not item['repetition'])
            judged[arm].append(item)
    before, after = judged['base'], judged[task['arm']]
    gained = [i for i,(b,a) in enumerate(zip(before, after)) if a['hit'] and not b['hit']]
    lost = [i for i,(b,a) in enumerate(zip(before, after)) if b['hit'] and not a['hit']]
    scores = dict(base=sum(x['hit'] for x in before), after=sum(x['hit'] for x in after),
                  n=spec['n'], gained=len(gained), lost=len(lost),
                  gained_indices_0based=gained, lost_indices_0based=lost,
                  base_solid=sum(x['solid'] for x in before), after_solid=sum(x['solid'] for x in after),
                  base_truncated=sum(x['truncated'] for x in before), after_truncated=sum(x['truncated'] for x in after),
                  base_repetition=sum(x['repetition'] for x in before), after_repetition=sum(x['repetition'] for x in after),
                  base_stop=sum(x['finish'] == 'stop' for x in before), after_stop=sum(x['finish'] == 'stop' for x in after),
                  base_wall_s=out['results']['base'][suite]['think_off']['wall_s'],
                  adapter_wall_s=out['results'][task['arm']][suite]['think_off']['wall_s'])
    if suite == 'i62':
        scores['metric'] = 'target-string hit, not full-answer factual correctness'
        scores['base_normalized_full_answer_match'] = sum(x['normalized_full_answer_match'] for x in before)
        scores['after_normalized_full_answer_match'] = sum(x['normalized_full_answer_match'] for x in after)
    need(scores['after'] - scores['base'] == len(gained) - len(lost), 'Pairwise arithmetic mismatch')
    journal_report = audit_journal(plan, task, output, out)
    return dict(task=task, checkpoint_sha256=cp['sha256'], input_sha256=spec['sha256'],
                output_sha256=sha(output), journal=journal_report, plan_sha256=sha(PLAN), scores=scores, per_question=judged)


def completed_attempt(plan, task):
    root = HERE / 'tasks' / task['id']
    if not root.exists():
        return None
    for marker in sorted(root.glob('attempt_*/complete.json')):
        try:
            meta = load(marker)
        except (ValueError, OSError):
            continue  # Interrupted marker is preserved and will not count as complete.
        output = marker.parent / 'paired.json'
        need(sha(output) == meta['output_sha256'], f'Completed output was modified: {output}')
        need(sha(marker.parent / 'verified.json') == meta['verified_sha256'], 'Verified report changed')
        if meta['plan_sha256'] == sha(PLAN):
            report = audit_pair(plan, task, output)
            return marker.parent, report
        need(meta['plan_sha256'] == PRIOR_PLAN_HASH, f'Unknown prior plan: {marker}')
        old = load(PRIOR_PLAN)
        need(task in old['tasks'] and old['checkpoints'][task['arm']] == plan['checkpoints'][task['arm']]
             and old['inputs'][task['suite']] == plan['inputs'][task['suite']], 'Prior task contract differs')
        report = audit_pair(plan, task, output)
        report['adoption'] = dict(prior_plan_sha256=PRIOR_PLAN_HASH, prior_complete_sha256=sha(marker),
                    prior_verified_sha256=meta['verified_sha256'], prior_output_sha256=meta['output_sha256'],
                    original_attempt=relative(marker.parent), regenerated=False)
        adoption = HERE / 'adoptions_v4' / task['id'] / marker.parent.name
        adoption.mkdir(parents=True, exist_ok=True)
        target = adoption / 'verified.json'
        if target.exists():
            need(load(target) == report, 'Existing adoption report differs')
        else:
            create_json(target, report)
        return marker.parent, report
    return None


def ensure_no_live_workers():
    """Fail closed for any recorded live PID; never kill a process, including reused PIDs."""
    for started in (HERE / 'tasks').glob('*/attempt_*/started.json'):
        pid = int(load(started)['pid'])
        if os.name == 'nt':
            import ctypes
            from ctypes import wintypes
            kernel = ctypes.WinDLL('kernel32', use_last_error=True)
            kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
            kernel.OpenProcess.restype = wintypes.HANDLE
            kernel.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
            kernel.GetExitCodeProcess.restype = wintypes.BOOL
            kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
            kernel.CloseHandle.restype = wintypes.BOOL
            handle = kernel.OpenProcess(0x1000, False, pid)
            if not handle:
                need(ctypes.get_last_error() == 87, f'Cannot establish worker PID {pid} exited: {started}')
                continue
            try:
                code = wintypes.DWORD()
                need(kernel.GetExitCodeProcess(handle, ctypes.byref(code)), f'Cannot inspect PID {pid}')
                alive = code.value == 259
            finally:
                kernel.CloseHandle(handle)
        else:
            try:
                os.kill(pid, 0)
                alive = True
            except ProcessLookupError:
                alive = False
            except PermissionError:
                alive = True
        need(not alive, f'Recorded worker PID {pid} is still alive (or PID was reused); no GPU task launched. Inspect manually: {started}')


@contextlib.contextmanager
def run_lock():
    # OS-released lock survives crashes safely; no stale-lock deletion required.
    with (HERE / 'run.lock').open('a+b') as handle:
        handle.seek(0)
        if os.name == 'nt':
            import msvcrt
            handle.write(b'0'); handle.flush(); handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == 'nt':
                handle.seek(0); msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def run_tasks(plan, task_id=None):
    selected = [t for t in plan['tasks'] if task_id is None or t['id'] == task_id]
    need(bool(selected), 'Unknown task id')
    with run_lock():
        ensure_no_live_workers()
        for task in selected:
            previous = completed_attempt(plan, task)
            if previous:
                print(f'SKIP verified complete {task["id"]}', flush=True)
                continue
            folder = HERE / 'tasks' / task['id'] / ('attempt_' + dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ_') + uuid.uuid4().hex[:8])
            folder.mkdir(parents=True, exist_ok=False)
            create_json(folder / 'launch.json', dict(task=task, plan_sha256=sha(PLAN)))
            print(f'START {task["id"]}: {folder.name}', flush=True)
            with (folder / 'process.log').open('x', encoding='utf-8') as log:
                rc = subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()), '--worker',
                                     '--task', task['id'], '--attempt', str(folder)],
                                    cwd=ROOT, env={**os.environ, 'PYTHONUTF8': '1', 'USE_TORCH': '1', 'USE_TF': '0', 'USE_FLAX': '0'},
                                    stdout=log, stderr=subprocess.STDOUT).returncode
            if rc:
                create_json(folder / 'failed.json', dict(exit_code=rc, preserved=True))
                raise RuntimeError(f'Evaluation failed ({rc}): {folder}; retry --run creates a NEW attempt and skips completed tasks.')
            report = audit_pair(plan, task, folder / 'paired.json')
            create_json(folder / 'verified.json', report)
            create_json(folder / 'complete.json', dict(plan_sha256=sha(PLAN),
                        output_sha256=sha(folder / 'paired.json'), verified_sha256=sha(folder / 'verified.json')))
            print(f'COMPLETE {task["id"]}: {report["scores"]}', flush=True)


def worker(plan, task_id, folder):
    task = next(t for t in plan['tasks'] if t['id'] == task_id)
    folder = Path(folder).resolve()
    need(folder.parent == (HERE / 'tasks' / task_id).resolve(), 'Worker attempt path outside designated task')
    need(load(folder / 'launch.json') == dict(task=task, plan_sha256=sha(PLAN)), 'Worker launch mismatch')
    create_json(folder / 'started.json', dict(pid=os.getpid(), plan_sha256=sha(PLAN)))
    os.environ['STRATA_EVAL_BATCH'] = '1'
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    for path in ('training', 'training/bench', 'training/evidence'):
        sys.path.insert(0, str(ROOT / path))
    import eval_retained as wrapper
    from torcheng import TorchEng
    spec = plan['inputs'][task['suite']]
    cp = plan['checkpoints'][task['arm']]
    wrapper.evalgen.SETS[task['suite']] = (str(ROOT / spec['path']), (spec['max_new'], spec['max_new']), spec['kind'], spec['target'])
    original_gen = TorchEng.gen
    original_set = wrapper.eval_unified._run_set
    state = {'question': 0, 'set': 0}
    with (folder / 'generations.jsonl').open('x', encoding='utf-8') as journal:
        def gen(engine, ids, max_new):
            tokens, ms = original_gen(engine, ids, max_new)
            state['question'] += 1
            arm = 'base' if state['set'] == 0 else task['arm']
            journal.write(json.dumps(dict(question=state['question'], arm=arm, suite=task['suite'],
                               prompt_ids=list(ids), generated_ids=tokens, full_text=engine.tok.decode(tokens, skip_special_tokens=False),
                               finish=engine.last_finish, max_new=max_new, wall_ms=ms), ensure_ascii=False) + '\n')
            journal.flush()
            print(f'{arm}/{task["suite"]} answer {state["question"]}: {len(tokens)} tokens', flush=True)
            return tokens, ms
        def run_set(eng, tok, render, st, max_new, max_context):
            result = original_set(eng, tok, render, st, max_new, max_context)
            journal.write(json.dumps(dict(set_complete=st['name'], arm='base' if state['set'] == 0 else task['arm'], record=result), ensure_ascii=False) + '\n')
            journal.flush()
            state['set'] += 1
            return result
        TorchEng.gen = gen
        wrapper.eval_unified._run_set = run_set
        sys.argv = ['eval_retained.py', '--backend', 'torch', '--model', str(MODEL),
                    '--model-backend', 'hf', '--device', 'cuda', '--dtype', 'bfloat16',
                    '--inject-rank', str(cp['rank']), '--inject-alpha', str(cp['alpha']), '--targets', cp['targets'],
                    '--arms', f'{task["arm"]}={ROOT / cp["path"]}', '--sets', task['suite'],
                    '--channels', 'think_off', '--max-context', '8192', '--out', str(folder / 'paired.json'),
                    '--work', str(folder / 'work')]
        try:
            rc = wrapper.eval_unified.main()
            need(rc in (None, 0), f'Evaluator returned {rc}')
        finally:
            TorchEng.gen = original_gen
            wrapper.eval_unified._run_set = original_set


def verify(plan, require_complete=False):
    report = dict(status='prepared_not_started', plan_sha256=sha(PLAN), completed={}, pending=[])
    for task in plan['tasks']:
        item = completed_attempt(plan, task)
        if item:
            folder, result = item
            report['completed'][task['id']] = dict(attempt=relative(folder), scores=result['scores'], output_sha256=result['output_sha256'])
        else:
            report['pending'].append(task['id'])
    report['status'] = 'complete' if not report['pending'] else ('partial' if report['completed'] else 'prepared_not_started')
    need('torch' not in sys.modules, 'CPU verification unexpectedly imported torch')
    if require_complete:
        need(not report['pending'], f'Incomplete: {len(report["pending"])} tasks pending')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--run', action='store_true')
    mode.add_argument('--verify', action='store_true')
    mode.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--task', help='Optional exact task id for --run')
    parser.add_argument('--attempt', help=argparse.SUPPRESS)
    parser.add_argument('--require-complete', action='store_true', help='--verify fails if any task is pending')
    args = parser.parse_args()
    if args.run or args.worker or args.verify:
        plan = check_frozen()
        if args.run:
            run_tasks(plan, args.task)
        elif args.worker:
            worker(plan, args.task, args.attempt)
        else:
            verify(plan, args.require_complete)
    else:
        prepare()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
