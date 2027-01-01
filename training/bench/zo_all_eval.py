"""Independent greedy evaluation for the Qwen3.5-0.8B all-projection NF4 experiment.

python training/bench/zo_all_eval.py --model DIR --artifact DIR --out NEW_DIR \
    [--adapter adapter.npz] --identity held.jsonl --generic prompts.jsonl

Omit --adapter for the base. eval.json keeps full answers. Generic evaluation
writes refs.json; reuse it with --refs to score exactly the same base tokens.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache, DynamicLayer

BENCH = str(Path(__file__).resolve().parent)
if BENCH not in sys.path:
    sys.path.insert(0, BENCH)
import zo_all  # noqa: E402
from common.evalgen import score  # noqa: E402

LIMITS = dict(train=128, identity=128, arc=32, val=32, test=32, generic=64)


def quantize(x):
    x = x.float()
    scale = x.abs().amax(dim=-1, keepdim=True) / 127
    codes = (x / scale.clamp_min(1e-30)).round_().clamp_(-127, 127)
    return codes.to(torch.int8), scale.half()


class Int8Layer(DynamicLayer):
    """Append-only full attention for one greedy sequence; never store dense K/V."""

    def update(self, key_states, value_states, *args, **kwargs):
        k, ks = quantize(key_states)
        v, vs = quantize(value_states)
        if self.is_initialized:
            ks = torch.cat((self.key_scale, ks), dim=-2)
            vs = torch.cat((self.value_scale, vs), dim=-2)
        self.key_scale, self.value_scale = ks, vs
        keys, values = super().update(k, v)
        return (keys.float() * ks).bfloat16(), (values.float() * vs).bfloat16()


def int8_cache(config):
    cache = DynamicCache(config=config)
    for i, kind in enumerate(config.layer_types):
        if kind == 'full_attention':  # leave the recurrent and convolution states alone
            cache.layers[i] = Int8Layer()
    return cache


def chat_ids(tok, prompt):
    chat = [dict(role='user', content=prompt)]
    return list(tok.apply_chat_template(chat, tokenize=True, add_generation_prompt=True)['input_ids'])


@torch.inference_mode()
def generate(model, prompt_ids, eos, max_new):
    cache = int8_cache(model.config)
    ids = torch.tensor([prompt_ids], device=model.lm_head.weight.device)
    new = []
    for _ in range(max_new):
        out = model(input_ids=ids, past_key_values=cache, use_cache=True)
        ids = out.logits[:, -1].argmax(-1, keepdim=True)
        token = ids.item()
        if token == eos:
            return new, 'stop'
        new.append(token)
    return new, 'length'


def completion(model, tok, row, i, limit):
    prompt = chat_ids(tok, row['prompt'])
    new, finish = generate(model, prompt, tok.eos_token_id, limit)
    return dict(index=i, id=row.get('id', i), prompt=row['prompt'], prompt_ids=prompt,
                new_ids=new, finish=finish, text=tok.decode(new, skip_special_tokens=True))


def validate_refs(tok, rows, refs):
    if len(rows) != len(refs):
        raise ValueError('reference count mismatch')
    for i, (row, ref) in enumerate(zip(rows, refs)):
        if (ref.get('index', i) != i or ref.get('prompt') != row['prompt']
                or ref.get('prompt_ids') != chat_ids(tok, row['prompt'])):
            raise ValueError(f'reference prompt mismatch at row {i}')
        ids, finish = ref.get('new_ids'), ref.get('finish')
        if (not isinstance(ids, list) or finish not in ('stop', 'length')
                or len(ids) > LIMITS['generic'] or (finish == 'length') != (len(ids) == LIMITS['generic'])
                or any(type(t) is not int or not 0 <= t < len(tok) or t == tok.eos_token_id for t in ids)
                or ref.get('text') != tok.decode(ids, skip_special_tokens=True)):
            raise ValueError(f'invalid reference continuation at row {i}')


def counts(rows):
    stop = sum(r['finish'] == 'stop' for r in rows)
    return dict(n=len(rows), stop=stop, length=len(rows) - stop)


@torch.inference_mode()
def drift(model, refs):
    """Teacher force only generated base tokens, excluding EOS and prompt padding."""
    lengths = [len(r['new_ids']) for r in refs]
    report = dict(**counts(refs), empty=lengths.count(0), n_tokens=sum(lengths),
                  mode='teacher_forced_base_continuations_no_cache_no_eos')
    if not report['n_tokens']:
        return dict(**report, nll=None, agree=None, exact=0)
    # Batch.positions selects the logits immediately preceding each target token.
    examples = [zo_all.Example(r['prompt_ids'] + r['new_ids'], len(r['prompt_ids']) - 1, content=0)
                for r in refs]
    batch = zo_all.Batch(examples, model.lm_head.weight.device)
    hidden = model.model(input_ids=batch.ids, attention_mask=batch.mask, use_cache=False).last_hidden_state
    chosen = hidden.flatten(0, 1)[batch.positions]
    losses, hits = [], []
    for h, target in zip(chosen.split(256), batch.targets.split(256)):
        logits = model.lm_head(h).float()
        losses.append(F.cross_entropy(logits, target, reduction='none'))
        hits.append(logits.argmax(-1) == target)
        del logits
    hit = torch.cat(hits)
    exact = sum(bool(row.all()) for row in hit.split(lengths) if row.numel())
    return dict(**report, nll=torch.cat(losses).mean().item(), agree=hit.float().mean().item(), exact=exact)


def first_label(text):
    match = re.search(r'(?<![A-Za-z])[A-D](?![A-Za-z])', text)
    return match.group() if match else ''


def evaluate(model, tok, name, rows):
    records = []
    for i, row in enumerate(rows):
        answer = completion(model, tok, row, i, LIMITS[name])
        text, finish, gold = answer['text'], answer['finish'], row.get('answer', row.get('gold'))
        record = dict(index=i, id=answer['id'], prompt=row['prompt'], generated=text,
                      finish=finish, new_tokens=len(answer['new_ids']))
        if name in ('train', 'identity'):
            # Held rows supply just the target string; training rows supply the whole reply.
            verdict = score(text, gold, finish)
            record.update(gold=gold, hit=verdict['hit'], clean=verdict['clean'], how=verdict['how'],
                          exact=text == gold)
        else:
            pred = first_label(text)
            gold = gold.strip().upper()
            record.update(gold=gold, prediction=pred, hit=pred == gold,
                          strict_hit=finish == 'stop' and text.strip() == gold)
        records.append(record)
    report = dict(**counts(records), hits=sum(r['hit'] for r in records), records=records)
    if name in ('train', 'identity'):
        report.update(clean=sum(r['clean'] for r in records), exact=sum(r['exact'] for r in records))
    else:
        report['strict_hits'] = sum(r['strict_hit'] for r in records)
        report['answered'] = sum(bool(r['prediction']) for r in records)
        # Keep numeric ARC rows in the denominator, as in the historical A-D protocol.
        report['unsupported_labels'] = sum(r['gold'] not in 'ABCD' for r in records)
    return report


def inputs(cfg):
    groups = {name: zo_all.rows(path) for name in LIMITS if (path := getattr(cfg, name))}
    refs = None
    if cfg.refs:
        refs = json.loads(cfg.refs.read_text(encoding='utf-8-sig'))
        if not isinstance(refs, list) or not refs:
            raise ValueError('expected a nonempty list of references')
        groups.setdefault('generic', refs)
    for name, rows in groups.items():
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get('prompt'), str):
                raise ValueError(f'invalid {name} prompt')
            if name != 'generic':
                gold = row.get('answer', row.get('gold'))
                if not isinstance(gold, str) or not gold.strip():
                    raise ValueError(f'invalid {name} answer')
                labels = 'ABCD1234' if name == 'arc' else 'ABCD'
                if name in ('arc', 'val', 'test') and (
                        len(gold.strip()) != 1 or gold.strip().upper() not in labels):
                    raise ValueError(f'invalid {name} label')
    zo_all.check_disjoint(*groups.values())
    return groups, refs


def write(path, data):
    with path.open('x', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


@torch.inference_mode()
def run(cfg):
    from transformers import AutoTokenizer

    groups, refs = inputs(cfg)
    cfg.out.mkdir(parents=True, exist_ok=False)
    tok = AutoTokenizer.from_pretrained(cfg.model, local_files_only=True)
    if refs is not None:
        validate_refs(tok, groups['generic'], refs)
    bound = False
    rank, alpha = 1, 2
    if cfg.adapter:
        with np.load(cfg.adapter, allow_pickle=False) as data:
            bound = '__base_id__' in data
            rank, alpha = data['__rank__'].item(), data['__alpha__'].item()
        if type(rank) is not int or rank < 1 or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError('invalid adapter rank or alpha')
    model, mods = zo_all.zo_nf4.load(cfg.artifact, cfg.model, torch.device('cuda'), rank, alpha, 'cache')
    base_id = getattr(model, 'base_id', None)
    if 'generic' in groups:
        rows = groups.pop('generic')
        if refs is None:  # always generate on the base, before enabling any adapter
            refs = [completion(model, tok, row, i, LIMITS['generic']) for i, row in enumerate(rows)]
            for r in refs:
                r['base_id'] = base_id
        if any(r.get('base_id') != base_id for r in refs):
            raise ValueError('reference base identity differs or missing; regenerate references')
        write(cfg.out / 'refs.json', refs)
    if cfg.adapter:
        zo_all.reload(cfg.adapter, mods, rank, alpha)
    report = dict(adapter=cfg.adapter.name if cfg.adapter else None, backend='cache', kv='int8',
                  base_id=base_id, adapter_bound=bound,
                  adapter_sha256=zo_all.fingerprint(cfg.adapter) if cfg.adapter else None,
                  input_sha256={k: zo_all.fingerprint(p) for k in LIMITS if (p := getattr(cfg, k))})
    if refs is not None:
        report['refs_sha256'] = zo_all.fingerprint(cfg.out / 'refs.json')
        report['generic'] = drift(model, refs)
        if cfg.generate_generic:
            same = []
            for r in refs:
                ids, finish = generate(model, r['prompt_ids'], tok.eos_token_id, LIMITS['generic'])
                same.append(ids == r['new_ids'] and finish == r['finish'])
            report['generic']['greedy_exact'] = sum(same)
            report['generic']['greedy_changed_indices'] = [i for i, ok in enumerate(same) if not ok]
    for name, rows in groups.items():
        report[name] = evaluate(model, tok, name, rows)
    write(cfg.out / 'eval.json', report)
    return report


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'artifact', 'out'):
        ap.add_argument('--' + name, type=Path, required=True)
    ap.add_argument('--adapter', type=Path, metavar='NPZ')
    for name in LIMITS:
        ap.add_argument('--' + name, type=Path, metavar='JSONL')
    ap.add_argument('--refs', type=Path, metavar='JSON', help='base references; may replace --generic')
    ap.add_argument('--generate-generic', action='store_true', help='also compare free generation including stop')
    cfg = ap.parse_args(argv)
    if cfg.generate_generic and not (cfg.refs or cfg.generic):
        ap.error('--generate-generic needs --generic or --refs')
    if not cfg.refs and not any(getattr(cfg, name) for name in LIMITS):
        ap.error('select at least one dataset or --refs')
    return cfg


if __name__ == '__main__':
    run(parse())
