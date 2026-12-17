"""Isolated paired capability evaluation for twelve previously missing cells.

CPU-only: --prepare and --verify. GPU execution requires --run --confirm-gpu-idle;
this runner never trains, integrates results, or writes outside this directory.
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LEGACY = ROOT / 'training/evidence/2026-12-14-matrix-completion'
PLAN = HERE / 'frozen_plan_final.json'
V4_HASH = '71807f9426fdccafafdd93d2b1ac2bfa068eb3b4e3f37fae1053e16c3f75c58d'
V4_RUNNER_HASH = 'eb61679ae71d2152b96b5976f15d22e47691bb5dd7e5043fb755acaacd02f92a'
MODEL = Path('D:/Users/Admin/.cache/modelscope/models/Qwen/Qwen3___5-0___8B')
FIXED = ('quick_arith_hold32', 'id20', 'math_l45_24', 'sud6h_24')
CAP_DATA = ROOT / 'training/evidence/2026-12-13-matrix-audit/eval_data'

R16 = ROOT / 'training/evidence/2026-12-11/basersi_guard_r16_clean'
BP520 = ROOT / 'training/evidence/2026-12-12-practical/runs/backward_sft_long520'
MEZO = ROOT / 'training/evidence/2026-12-11/mezo_exact_head32'
LINEAR = ROOT / 'training/evidence/2026-12-11/mezo_linearized_head32'


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def rel(path):
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def create_json(path, obj):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write('\n')


def legacy_runner():
    path = LEGACY / 'complete_capabilities.py'
    plan_path = LEGACY / 'frozen_plan_v4.json'
    need(sha(plan_path) == V4_HASH, 'Frozen v4 plan hash changed')
    need(sha(path) == V4_RUNNER_HASH, 'Frozen v4 runner hash changed')
    old = load(plan_path)
    need(old['schema'] == 'matrix-capability-completion-v4', 'Unexpected inherited protocol')
    spec = importlib.util.spec_from_file_location('extra_capabilities_legacy_v4', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.HERE = HERE
    module.PLAN = PLAN
    module.PRIOR_PLAN = plan_path
    module.PRIOR_PLAN_HASH = V4_HASH
    # The inherited scheduler uses this global to launch its worker subprocess.
    module.__file__ = str(Path(__file__).resolve())
    module.SUITES = {name: dict(module.SUITES[name]) for name in FIXED}
    need('torch' not in sys.modules, 'Importing the CPU wrapper loaded torch')
    return module, old


def source_checkpoint_contracts(old):
    """Pin each checkpoint and all evidence needed to identify its training source."""
    from numpy import load as np_load

    r16_meta_path = R16 / 'adapter.meta.json'
    r16_manifest_path = R16 / 'manifest.json'
    r16_resource_path = R16 / 'resource_summary.json'
    r16_pair_path = ROOT / 'training/evidence/2026-12-11/paired_basersi.json'
    r16_meta = load(r16_meta_path)
    r16_manifest = load(r16_manifest_path)
    r16_resource = load(r16_resource_path)
    r16_pair = load(r16_pair_path)
    r16_adapter = R16 / 'adapter.npz'
    need((r16_meta['rank'], float(r16_meta['alpha']), r16_meta['rounds'], r16_meta['fit_dtype']) ==
         (16, 16.0, 2, 'float32'), 'BaseRSI r16 metadata mismatch')
    need(r16_meta['hooks'] == ['down'] and r16_meta['n_train'] == 62 and r16_meta['n_null'] == 32,
         'BaseRSI r16 mixed-source metadata mismatch')
    need(Path(r16_manifest['args'][r16_manifest['args'].index('--out') + 1]).resolve() == r16_adapter.resolve(),
         'BaseRSI manifest does not identify the pinned checkpoint')
    need(r16_resource['exit_code'] == 0, 'BaseRSI training run did not exit successfully')
    prior_arm = r16_pair['arms']['basersi_clean']
    need(Path(prior_arm['src']).resolve() == r16_adapter.resolve() and
         prior_arm['rank'] == 16 and float(prior_arm['alpha']) == 16.0,
         'Historical BaseRSI paired evaluation does not match the pinned r16 checkpoint')
    need(r16_pair['torch']['rank'] == 16 and float(r16_pair['torch']['alpha']) == 16.0 and
         r16_pair['torch']['backend'] == 'hf' and r16_pair['torch']['dtype'] == 'bfloat16',
         'Historical BaseRSI evaluation protocol differs from the pinned checkpoint')
    r16_args = r16_manifest['args']
    train_identity = Path(r16_args[r16_args.index('--prompts') + 1]).resolve()
    train_null = Path(r16_args[r16_args.index('--null-prompts') + 1]).resolve()
    need(train_identity.is_file() and train_null.is_file(), 'BaseRSI training inputs are missing')
    need(sha(train_identity) == old['prior_evidence_sha256'].get(
        'training/evidence/2026-12-13-i62-complete/manifest.json', '') or
        sha(train_identity) == sha(ROOT / 'training/evidence/2026-12-11/data/identity62_en.jsonl'),
        'BaseRSI identity training input cannot be matched to archived I62 input')
    need(sha(train_null) == sha(ROOT / 'training/evidence/2026-12-11/data/null32.jsonl'),
         'BaseRSI null32 training input differs from its archived source')
    r16_z = np_load(str(r16_adapter), allow_pickle=False)
    need(int(r16_z['rank']) == 16 and float(r16_z['alpha']) == 16.0,
         'BaseRSI adapter archive geometry differs from metadata')

    bp_cp = BP520 / 'adapter.pt'
    bp_meta_path = BP520 / 'adapter.pt.meta.json'
    candidates_path = ROOT / 'training/evidence/2026-12-12-practical/candidates.json'
    candidate = next(x for x in load(candidates_path) if x['name'] == 'backward_sft_long520' and x['step'] == 520)
    need(Path(candidate['path']).resolve() == bp_cp.resolve() and sha(bp_cp) == candidate['sha256'],
         'Backprop step520 checkpoint does not match the frozen candidate record')
    bp_meta = load(bp_meta_path)
    need((bp_meta['rank'], float(bp_meta['alpha']), bp_meta['steps_done'], bp_meta['targets']) ==
         (4, 8.0, 520, 'auto'), 'Backprop step520 metadata mismatch')
    bp_data = Path(bp_meta['data_path']).resolve()
    need(sha(bp_data) == bp_meta['data_sha256'], 'Backprop step520 training-data hash mismatch')

    curve_manifest_path = ROOT / 'training/evidence/2026-12-13-i62-curve/manifest.json'
    curve_verified_path = ROOT / 'training/evidence/2026-12-13-i62-curve/verified.json'
    curve_manifest = load(curve_manifest_path)
    curve_verified = load(curve_verified_path)
    need(curve_manifest['model_config_sha256'] == old['model_config_sha256'],
         'MeZO curve model config differs from frozen model')
    need(curve_manifest['protocol']['rank'] == 4 and curve_manifest['protocol']['alpha'] == 8,
         'MeZO curve protocol differs from rank4/alpha8')
    mezo_checkpoints = {}
    for step in (1000, 2000):
        key = f'mezo_step{step}'
        cp = MEZO / f'adapter.step{step}.npz'
        expected = curve_verified['checkpoint_sha256'][key]
        need(sha(cp) == expected == curve_manifest['arms'][key]['sha256'],
             f'MeZO step{step} checkpoint hash mismatch')
        z = np_load(str(cp), allow_pickle=False)
        need(int(z['rank']) == 4 and float(z['alpha']) == 8.0,
             f'MeZO step{step} checkpoint geometry mismatch')
        mezo_checkpoints[step] = cp

    linear_meta_path = LINEAR / 'meta.json'
    linear_cp = LINEAR / 'adapter.npz'
    linear_verified_path = ROOT / 'training/evidence/2026-12-13-matrix-audit/linearized_checkpoint_verified.json'
    linear_pair_path = ROOT / 'training/evidence/2026-12-13-matrix-audit/linearized_hold32_verified.json'
    linear_meta = load(linear_meta_path)
    linear_verified = load(linear_verified_path)
    linear_z = np_load(str(linear_cp), allow_pickle=False)
    need(linear_verified['checkpoint_sha256'] == sha(linear_cp), 'Linearized checkpoint hash mismatch')
    need(int(linear_z['rank']) == 4 and float(linear_z['alpha']) == 8.0 and linear_meta['steps_done'] == 3000,
         'Linearized checkpoint metadata mismatch')

    evidence_paths = [
        r16_meta_path, r16_manifest_path, r16_resource_path, r16_pair_path,
        train_identity, train_null,
        bp_meta_path, candidates_path, bp_data,
        curve_manifest_path, curve_verified_path, MEZO / 'meta.json',
        linear_meta_path, linear_verified_path, linear_pair_path,
        HERE / 'frozen_plan.json',
    ]
    source_checkpoints = {
        'SFT_BaseRSI_r16': dict(path=rel(r16_adapter), sha256=sha(r16_adapter), rank=16, alpha=16.0,
                                targets='auto', metadata_path=rel(r16_meta_path),
                                metadata_sha256=sha(r16_meta_path),
                                training_manifest_path=rel(r16_manifest_path),
                                training_manifest_sha256=sha(r16_manifest_path),
                                training_inputs=[dict(path=rel(train_identity), sha256=sha(train_identity)),
                                                 dict(path=rel(train_null), sha256=sha(train_null))],
                                note='Historical mixed-source I62 + null32 BaseRSI; not a single-dataset SFT control.'),
        'SFT_backprop_step520': dict(path=rel(bp_cp), sha256=sha(bp_cp), rank=4, alpha=8.0,
                                     targets='auto', metadata_path=rel(bp_meta_path),
                                     metadata_sha256=sha(bp_meta_path), training_data_path=rel(bp_data),
                                     training_data_sha256=sha(bp_data), steps=520,
                                     note='Post-selection diagnostic checkpoint; not the selected winner.'),
        'SFT_MeZO_step1000': dict(path=rel(mezo_checkpoints[1000]), sha256=sha(mezo_checkpoints[1000]),
                                  rank=4, alpha=8.0, targets='auto', training_curve='i62-curve'),
        'SFT_MeZO_step2000': dict(path=rel(mezo_checkpoints[2000]), sha256=sha(mezo_checkpoints[2000]),
                                  rank=4, alpha=8.0, targets='auto', training_curve='i62-curve'),
        'SFT_MeZO_linearized': dict(path=rel(linear_cp), sha256=sha(linear_cp), rank=4, alpha=8.0,
                                    targets='auto', metadata_path=rel(linear_meta_path),
                                    metadata_sha256=sha(linear_meta_path), training_data_path=rel(train_identity),
                                    training_data_sha256=sha(train_identity), steps=3000,
                                    reused_prior_capability_evidence=[rel(linear_verified_path), rel(linear_pair_path)]),
    }
    return source_checkpoints, evidence_paths


def make_plan(module, old):
    checkpoints, evidence_paths = source_checkpoint_contracts(old)
    suite_inputs = {name: dict(old['inputs'][name]) for name in FIXED}
    # Use the frozen v4 capability snapshots, including the exact Sudoku-6x6 source.
    for name, spec in suite_inputs.items():
        data_path = ROOT / spec['path']
        module.need(sha(data_path) == spec['sha256'], f'Capability input changed: {name}')
        data = module.rows(data_path)
        module.need(len(data) == spec['n'] and len({row['prompt'] for row in data}) == spec['n'],
                    f'Capability input shape/uniqueness mismatch: {name}')
        module.need(all('answer' in row for row in data), f'Capability gold answers missing: {name}')
    tok = module.cpu_tokenizer()
    for name, spec in suite_inputs.items():
        data = module.rows(ROOT / spec['path'])
        prompt_ids = [module.render_ids(tok, row['prompt']) for row in data]
        module.need(len(prompt_ids) == spec['n'] and len(set(prompt_ids)) == spec['n'],
                    f'Rendered prompt IDs are duplicated/incomplete: {name}')
        module.need(all(len(ids) < 8192 - 8 for ids in prompt_ids),
                    f'Prompt leaves no room under the frozen context limit: {name}')
        module.need(spec['max_new'] > 0 and spec['max_new'] <= 4096,
                    f'Unexpected generation budget: {name}')
    module.need('torch' not in sys.modules, 'CPU plan preflight unexpectedly imported torch')

    task_specs = [
        ('SFT_BaseRSI_r16', ('quick_arith_hold32', 'sud6h_24')),
        ('SFT_backprop_step520', ('id20', 'math_l45_24', 'sud6h_24')),
        ('SFT_MeZO_step1000', ('id20', 'math_l45_24', 'sud6h_24')),
        ('SFT_MeZO_step2000', ('id20', 'math_l45_24', 'sud6h_24')),
        ('SFT_MeZO_linearized', ('sud6h_24',)),
    ]
    tasks = [dict(id=f'{arm}__{suite}', arm=arm, suite=suite)
             for arm, suites in task_specs for suite in suites]
    expected = {
        'quick_arith_hold32': 1 * 32 * 2,
        'id20': 3 * 20 * 2,
        'math_l45_24': 3 * 24 * 2,
        'sud6h_24': 5 * 24 * 2,
    }
    counts = {s: sum(1 for task in tasks if task['suite'] == s) * suite_inputs[s]['n'] * 2 for s in FIXED}
    module.need(len(tasks) == 12 and counts == expected and sum(counts.values()) == 568,
                f'Frozen target matrix/count mismatch: {counts}')

    src = dict(old['source_sha256'])
    src[rel(Path(__file__))] = sha(__file__)
    for p in (ROOT / 'training/evidence/2026-12-14-matrix-completion/complete_capabilities.py',
              ROOT / 'training/eval_unified.py'):
        src[rel(p)] = sha(p)
    evidence = {rel(p): sha(p) for p in evidence_paths}
    evidence[rel(LEGACY / 'frozen_plan_v4.json')] = V4_HASH
    return dict(
        schema='extra-capabilities-paired-v1',
        adopted_prior_plan=dict(path=rel(LEGACY / 'frozen_plan_v4.json'), sha256=V4_HASH),
        superseded_preflight_plan=dict(path=rel(HERE / 'frozen_plan.json'), sha256=sha(HERE / 'frozen_plan.json'),
                                       note='Initial CPU-only smoke snapshot; no tasks launched from this plan.'),
        purpose='Twelve isolated paired capability tasks for Qwen3.5-0.8B; no training, integration, or historical evidence mutation.',
        model=old['model'], model_config_sha256=old['model_config_sha256'],
        tokenizer_sha256=dict(old['tokenizer_sha256']),
        dependency_versions=dict(old['dependency_versions']),
        journal_protocol=old['journal_protocol'], protocol=dict(old['protocol']),
        checkpoints=checkpoints, inputs=suite_inputs, tasks=tasks,
        generation_counts=dict(tasks=12, capability_cells=12, base_adapter_pairs=12,
                               by_suite=counts, total_question_outputs=568,
                               reused_linearized_cells=['id20', 'math_l45_24'],
                               note='Each task generates its own fresh base and adapter answers; no base output is shared across tasks.'),
        source_sha256=src, prior_evidence_sha256=evidence,
        limitations=['BaseRSI r16 is historical mixed-source I62 + null32, not a clean single-source baseline.',
                     'Backprop step520 is a post-selection diagnostic checkpoint, not a selected winner.',
                     'Existing linearized ID20/MATH evidence is reused without token-ID journal; only linearized Sudoku is newly generated.',
                     'Capability sets are developed sets, not blind; floor/ceiling scores do not establish harmlessness.'])


def active_gpu_jobs():
    """Windows CIM gate copied in spirit from the frozen MMLU wrapper."""
    need(os.name == 'nt', 'GPU process safety check requires Windows CIM')
    script = 'Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId,Name,CommandLine | ConvertTo-Json -Compress'
    result = subprocess.run(['pwsh', '-NoProfile', '-Command', script], capture_output=True,
                            text=True, encoding='utf-8', check=True)
    processes = json.loads(result.stdout)
    if isinstance(processes, dict):
        processes = [processes]
    parents = {p['ProcessId']: p['ParentProcessId'] for p in processes}
    ancestors, current = set(), os.getpid()
    while current in parents and parents[current] not in ancestors:
        current = parents[current]
        ancestors.add(current)
    blockers = []
    for process in processes:
        pid = process['ProcessId']
        if pid == os.getpid() or pid in ancestors:
            continue
        command = process.get('CommandLine') or ''
        encoded = re.search(r'-(?:EncodedCommand|enc|e)\s+([A-Za-z0-9+/=]+)', command, re.I)
        if encoded:
            try:
                command += ' ' + base64.b64decode(encoded.group(1)).decode('utf-16le')
            except (ValueError, UnicodeError):
                pass
        command = command.replace('\\', '/').lower()
        mmlu = (('run_mmlu.py' in command and any(x in command for x in ('--run-all', '--worker', '--collect')))
                or ('continue_mmlu.py' in command and '--resume' in command))
        capability = any(name in command for name in ('complete_capabilities.py', 'run_capabilities.py')) \
            and any(flag in command for flag in ('--run', '--worker'))
        training = '2026-12-14-mmlu-training' in command and any(name in command for name in (
            'training/mezo/mezo.py', 'training/backward/sft.py', 'training/backward/grpo.py',
            'measure_training_memory.ps1'))
        if mmlu or capability or training:
            blockers.append(dict(pid=pid, name=process.get('Name')))
    return blockers


def context():
    module, old = legacy_runner()
    module.make_plan = lambda: make_plan(module, old)
    module.active_gpu_jobs = active_gpu_jobs
    return module, old


def prepare(module, old):
    plan = make_plan(module, old)
    if PLAN.exists():
        need(load(PLAN) == plan, 'Frozen extra-capabilities plan differs; preserve it and investigate.')
    else:
        create_json(PLAN, plan)
    need('torch' not in sys.modules, 'CPU prepare unexpectedly imported torch')
    print(json.dumps(dict(status='PREPARED', plan_sha256=sha(PLAN), task_count=len(plan['tasks']),
                          generation_counts=plan['generation_counts'], gpu_started=False,
                          model_loaded=False, torch_imported=False), ensure_ascii=False, indent=2))
    return plan


def check_frozen(module, old):
    need(PLAN.is_file(), 'Missing frozen plan; run CPU --prepare first')
    plan = load(PLAN)
    need(plan == make_plan(module, old), 'Frozen plan no longer matches recomputed checkpoint/input/source contract')
    module.check_frozen()
    return plan


def verify(module, plan, require_complete=False):
    report = module.verify(plan, False)
    report.update(schema='extra-capabilities-verification-v1', cpu_only=True,
                  plan_sha256=sha(PLAN), task_count=12, verified_task_count=len(report['completed']),
                  generation_counts=plan['generation_counts'])
    need('torch' not in sys.modules, 'CPU verification unexpectedly imported torch')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if require_complete:
        need(not report['pending'], f'Incomplete: {len(report["pending"])} tasks pending')
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    modes = ap.add_mutually_exclusive_group(required=True)
    modes.add_argument('--prepare', action='store_true')
    modes.add_argument('--verify', action='store_true')
    modes.add_argument('--run', action='store_true')
    modes.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--task')
    ap.add_argument('--attempt', help=argparse.SUPPRESS)
    ap.add_argument('--require-complete', action='store_true')
    ap.add_argument('--confirm-gpu-idle', action='store_true')
    args = ap.parse_args()
    module, old = context()
    if args.prepare:
        prepare(module, old)
        return 0
    plan = check_frozen(module, old)
    if args.verify:
        verify(module, plan, args.require_complete)
        return 0
    if args.run:
        need(args.confirm_gpu_idle, '--run requires explicit --confirm-gpu-idle')
        need(not module.active_gpu_jobs(), 'GPU evaluation/training process remains active')
        module.run_tasks(plan, args.task)
        verify(module, plan, False)
        return 0
    need(args.task and args.attempt, 'Worker requires a task ID and recorded attempt path')
    module.worker(plan, args.task, args.attempt)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
