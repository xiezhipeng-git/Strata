"""All text projections, NF4, forward-only ZO. Opt-in experiment for Qwen3.5-0.8B.

python training/bench/zo_all.py --model DIR --artifact DIR --train TRAIN.jsonl \
    --protect CONTROL.jsonl --out NEW_DIR --backend fused

By default each distinct answer gets one copy demonstration. This is a small dictionary
experiment, not an arbitrary-corpus trainer. No evaluation labels enter search.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import unicodedata

import numpy as np
import torch
import torch.nn.functional as F

TRAINING = Path(__file__).resolve().parents[1]
for path in (TRAINING, TRAINING / 'backward', TRAINING / 'bench'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import zo_nf4  # noqa: E402
from zo.forward_basis import (Factors, Score, fit_projection, margin_weights, search,  # noqa: E402
                              output_frames, signed_frames, sketch)


def is_writer(key):
    return key.endswith(('.down_proj', '.out_proj', '.o_proj'))


def sample_group(group, n, rng, diverse):
    """Optional farthest-first coverage, using only user tokens, never labels."""
    indices = rng.choice(len(group), n, replace=False)
    if not diverse or n == 1 or n == len(group):
        return [group[i] for i in indices]
    tokens = [set(x.ids[3:x.content + 1]) for x in group]
    distance = np.ones(len(group))
    selected = [int(indices[0])]
    while len(selected) < n:
        last = tokens[selected[-1]]
        distance = np.minimum(distance, [len(last ^ row) / max(1, len(last | row)) for row in tokens])
        distance[selected] = -1  # don't repeat a row even if every token set is identical
        selected.append(int(distance.argmax()))
    return [group[i] for i in selected]


def training_groups(by_answer, demos, cfg):
    """Pair each group with a demo; optionally keep a separate key for every row."""
    if cfg.per_prompt:
        groups, aligned = [], []
        for group, demo in zip(by_answer.values(), demos, strict=True):
            groups.extend([x] for x in group)
            aligned.extend([demo] * len(group))
        return groups, aligned
    rng = np.random.default_rng(cfg.seed)
    n = min(cfg.examples, min(map(len, by_answer.values())))
    return [sample_group(group, n, rng, cfg.diverse) for group in by_answer.values()], demos


def fingerprint(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def rows(path):
    data = [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    if not data:
        raise ValueError(f'empty dataset: {path.name}')
    return data


def check_disjoint(*groups):
    seen = set()
    for group in groups:
        for row in group:
            text = row['prompt'].split('Question:')[-1]
            key = ''.join(unicodedata.normalize('NFKC', text).casefold().split())
            if not key or key in seen:
                raise ValueError('empty or duplicate prompt within or across splits')
            seen.add(key)


@dataclass
class Example:
    ids: list
    start: int
    content: int
    control: bool = False

    @property
    def targets(self):
        return [] if self.control else self.ids[self.start + 1:]


def encode(tok, row):
    chat = [dict(role='user', content=row['prompt'])]
    prefix = list(tok.apply_chat_template(chat, tokenize=True, add_generation_prompt=True)['input_ids'])
    end = prefix.index(tok.eos_token_id)
    if end <= 3:
        raise ValueError('empty user span')
    ids = prefix
    if 'answer' in row:
        if not row['answer'].strip():
            raise ValueError('empty answer')
        chat.append(dict(role='assistant', content=row['answer']))
        ids = list(tok.apply_chat_template(chat, tokenize=True, add_generation_prompt=False)['input_ids'])
        if ids[:len(prefix)] != prefix or len(ids) <= len(prefix):
            raise ValueError('assistant prefix mismatch')
    return Example(ids, len(prefix) - 1, end - 1)


def guard_examples(tok, controls, independent, limit):
    if independent is None:
        return controls[:limit]
    if not independent or len(independent) > limit:
        raise ValueError('independent guard must have 1 to --guard-rows prompts')
    out = []
    for row in independent:
        example = encode(tok, dict(prompt=row['prompt']))
        continuation = row.get('continuation')
        if continuation is not None:
            if (not isinstance(continuation, list) or not continuation
                    or any(type(t) is not int or not 0 <= t < len(tok) or t == tok.eos_token_id
                           for t in continuation)):
                raise ValueError('invalid guard continuation tokens')
            # Base-trajectory continuation positions are guard-only: no loss labels.
            example = Example(example.ids + continuation, example.start, example.content, control=True)
        out.append(example)
    return out


class Batch:
    def __init__(self, examples, device, *, guard_kl=False, guard_full=False, kv=None, kv_chunk=64):
        if guard_full and not guard_kl:
            raise ValueError('full guard positions require guard KL')
        self.guard_kl = guard_kl
        if kv not in (None, 'bf16', 'int8'):
            raise ValueError('kv must be None (one full forward), bf16 or int8')
        if not isinstance(kv_chunk, int) or isinstance(kv_chunk, bool) or kv_chunk <= 0:
            raise ValueError('kv_chunk must be a positive number of tokens')
        self.kv, self.kv_chunk = kv, kv_chunk
        width = max(len(x.ids) for x in examples)
        self.ids = torch.tensor([x.ids + [0] * (width - len(x.ids)) for x in examples], device=device)
        self.tokens = sum(len(x.ids) for x in examples)
        self.mask = (torch.arange(width, device=device)[None, :] < torch.tensor(
            [len(x.ids) for x in examples], device=device)[:, None]).long()
        self.positions = torch.tensor([i * width + j for i, x in enumerate(examples)
                                       if not x.control for j in range(x.start, len(x.ids) - 1)],
                                      device=device, dtype=torch.long)
        self.targets = self.ids.flatten()[self.positions + 1]
        self.last = torch.tensor([i * width + j for i, x in enumerate(examples) if not x.targets
                                  for j in range(3 if guard_full else x.start, len(x.ids))],
                                 device=device, dtype=torch.long)

    def change_masks(self):
        # A row's last input cannot affect any of its teacher-forced predictions.
        prediction = torch.zeros_like(self.mask, dtype=torch.bool)
        prediction.flatten()[self.positions] = True
        causal = torch.zeros_like(prediction)
        causal[:, :-1] = self.mask[:, 1:].bool() & prediction.any(1, keepdim=True)
        first = prediction.clone()
        first[:, 1:] &= ~prediction[:, :-1]
        prompt = causal & (~prediction | first)
        return {k: v.flatten() for k, v in dict(causal=causal, prompt=prompt,
                                                 prediction=prediction, first=first).items()}

    def task_change_masks(self, rows):
        if not 0 <= rows <= self.ids.shape[0]:
            raise ValueError('invalid task row count')
        masks = self.change_masks()
        for mask in masks.values():
            mask[rows * self.ids.shape[1]:] = False
        return masks

    def body(self, model, counts, phase):
        counts[phase + '_calls'] += 1
        counts[phase + '_tokens'] += self.tokens
        counts[phase + '_padded_tokens'] += self.ids.numel()
        if self.kv is None:
            hidden = model.model(input_ids=self.ids, attention_mask=self.mask, use_cache=False).last_hidden_state
        else:
            hidden = self.prefill(model)
        return hidden.flatten(0, 1)

    def prefill(self, model):
        """Chunked prefill: every chunk's full-attention layers read the stored K/V of the earlier chunks.

        kv='bf16' keeps a BF16 cache, which isolates the effect of chunking from that of quantization;
        kv='int8' stores 8-bit K/V through quant_kv_cache, the 125B target condition.
        """
        if self.kv == 'int8':
            from quant_kv_cache import QuantKVCache
            cache = QuantKVCache(8, 8, config=model.config, batch_int8=True)
        else:
            from transformers.cache_utils import DynamicCache
            cache = DynamicCache(config=model.config)
        width = self.ids.shape[1]
        dtype = model.model.embed_tokens.weight.dtype
        # A projection check mask is laid out for the whole batch; every chunk sees its own slice of it.
        checked = [m for m in model.modules() if isinstance(m, zo_nf4.Projection) and m.check is not None]
        whole = {m: m.check_mask for m in checked}
        before = {m: len(m.check) for m in checked}
        rows = torch.arange(self.ids.shape[0], device=self.ids.device)[:, None] * width
        out = []
        try:
            for s in range(0, width, self.kv_chunk):
                e = min(width, s + self.kv_chunk)
                # The default allocator keeps a ever larger freed segment per chunk (prefix-sized attention
                # scores); on Windows that reaches the whole card near 40K tokens and spills into shared system
                # memory. Releasing the unused cache after every chunk keeps the reservation at one chunk's
                # working set (8 chunks still reserved 38 GB at 128K and spilled again at 256K).
                if s and not (s // self.kv_chunk) % PREFILL_RELEASE_EVERY:
                    torch.cuda.empty_cache()
                index = (rows + torch.arange(s, e, device=self.ids.device)[None, :]).flatten()
                for m in checked:
                    if whole[m] is not None:
                        m.check_mask = whole[m][:, index] if whole[m].ndim == 2 else whole[m][index]
                out.append(model.model(input_ids=self.ids[:, s:e], attention_mask=prefill_mask(self.mask, s, e, dtype),
                                       past_key_values=cache, use_cache=True,
                                       cache_position=torch.arange(s, e, device=self.ids.device)).last_hidden_state)
        finally:
            for m in checked:
                m.check_mask = whole[m]
                # One record per call, as for the full forward: changed in any chunk counts as changed.
                if len(m.check) - before[m] > 1:
                    m.check[before[m]:] = [torch.stack(m.check[before[m]:]).any(0)]
        return torch.cat(out, 1)


PREFILL_RELEASE_EVERY = 1


def prefill_mask(padding_mask, s, e, dtype):
    """Additive 4D mask for the prefill chunk [s, e): query s+i attends the real keys 0..s+i.

    A query with no real key before it (left padding) keeps key 0 so its softmax stays finite and no NaN reaches
    the linear-attention state. Batch right-pads, so this never applies to its own rows.
    """
    real = padding_mask.bool()
    where = torch.arange(e, device=real.device)
    allowed = (where[s:e, None] >= where[None, :]) & real[:, None, :e]
    allowed |= ~allowed.any(-1, keepdim=True) & (where[None, None, :] == 0)
    return torch.where(allowed, 0., torch.finfo(dtype).min).to(dtype)[:, None]


def layout(groups, demos, protect, width, device, control_tail=0, control_spread=0):
    # Gather prediction positions and one user-content position per example.
    # Select the same number of examples per answer for the batched reduction.
    def pick(row, example):
        return [row * width + j for j in (example.content, *range(example.start, len(example.ids) - 1))]
    n = len(groups[0])
    task = [[j for g, group in enumerate(groups) for j in pick(g * n + i, group[i])] for i in range(n)]
    teacher_rows = {}
    teacher = []
    for example in demos:
        row = teacher_rows.setdefault(id(example), n * len(groups) + len(teacher_rows))
        teacher.extend(pick(row, example))
    control = []
    for i, example in enumerate(protect, n * len(groups) + len(teacher_rows)):
        if example.control:
            positions = range(3, len(example.ids))
        else:
            # Also constrain the shared prompt suffix, without predicting control labels.
            # Spread extra zero-response keys over the user span, not padding or labels.
            n = min(control_spread, max(0, example.content - 2))
            spread = (3 + j * (example.content - 3) // (n + 1) for j in range(1, n + 1))
            positions = sorted({example.start, example.content, example.content // 2, max(3, example.content - 1),
                                *range(max(3, example.start - control_tail + 1), example.start + 1), *spread})
        control.extend(i * width + j for j in positions)
    return tuple(torch.tensor(v, device=device) for v in (task, teacher, control))


@torch.inference_mode()
def extend_controls(model, controls, steps, eos, counts):
    """Use only the frozen base's own greedy continuations, never labels."""
    device = model.lm_head.weight.device
    active = list(controls)
    for x in active:
        x.control = True
    for _ in range(steps):
        if not active:
            break
        batch = Batch(active, device)
        h = batch.body(model, counts, 'control')
        last = torch.arange(len(active), device=device) * batch.ids.shape[1] + batch.mask.sum(1) - 1
        tokens = model.lm_head(h[last]).argmax(-1).tolist()
        for x, token in zip(active, tokens):
            if token != eos:
                x.ids.append(token)
        active = [x for x, token in zip(active, tokens) if token != eos]


@torch.inference_mode()
def prototypes(model, batch, hidden, groups, beta, head_rows, *, mix_first=False):
    """Compare token prototypes with the strongest competing token on the base.

    Compute means over prompts, in bounded head chunks. Content slots carry no
    prototype. Only training answers are used, never protection or test labels.
    """
    table = model.lm_head.weight
    if mix_first:
        # Each fitted group contributes once, including repeated per-prompt keys.
        first = torch.tensor([group[0].targets[0] for group in groups], device=table.device)
        center = F.normalize(table[first].float(), dim=1).mean(0)
    chunks_out = []
    start = 0
    for group in groups:
        n, length = len(group), len(group[0].targets)
        ids = batch.positions[start:start + n * length].view(n, length)
        start += n * length
        if n > head_rows:
            raise ValueError('head-rows must be at least examples per answer')
        values = []
        for positions in ids.split(head_rows // n, dim=1):
            # Use actual base predictions, not derivatives of the head or loss.
            logits = model.lm_head(hidden[positions]).float().mean(0)
            target = batch.ids.flatten()[positions[0] + 1]
            logits.scatter_(1, target[:, None], -torch.inf)
            pos = F.normalize(table[target].float(), dim=1)
            neg = F.normalize(table[logits.argmax(1)].float(), dim=1)
            direction = pos - beta * neg
            if mix_first and not values:
                # Preserve the screened FP32 difference of two prototypes. Using
                # neg directly changes BF16 rounding before the margin pilots.
                contrast = pos[0] - neg[0]
                direction[0] = pos[0] - .5 * center - .5 * (pos[0] - contrast)
            values.append(direction)
        chunks_out.extend([values[0].new_zeros(1, values[0].shape[1]), *values])
    return torch.cat(chunks_out)[1:]


@torch.inference_mode()
def collect(model, mods, groups, demos, protect, cfg, generator, counts, readout):
    device = model.lm_head.weight.device
    # Repeated answer text needs only one teacher forward, even with per-prompt keys.
    teachers = list({id(d): d for d in demos}.values())
    batch = Batch([x for group in groups for x in group] + teachers + protect, device)
    task, teacher, control = layout(groups, demos, protect, batch.ids.shape[1], device,
                                    cfg.control_tail, cfg.control_spread)
    basis = {}

    def capture(key):
        def hook(mod, inputs, output):
            x = inputs[0].reshape(batch.ids.numel(), -1)
            y = output.reshape(batch.ids.numel(), -1)
            writer = is_writer(key)
            f = fit_projection(x[task], y[task], y[teacher], x[control], ridge=cfg.ridge,
                               scale=mod.scale, readout=readout if writer else None,
                               readout_gain=cfg.gain)
            if cfg.random and not cfg.margin:
                f.randomize(generator)
            mod.A.copy_(f.a)
            basis[key] = f.b.to(mod.B.dtype)
        return hook

    hooks = [mod.register_forward_hook(capture(key)) for key, mod in mods.items()]
    try:
        batch.body(model, counts, 'basis')
    finally:
        for hook in hooks:
            hook.remove()
    if basis.keys() != mods.keys():
        raise ValueError('some projections were never called')
    valid = torch.stack([torch.isfinite(m.A).all() & torch.isfinite(basis[k]).all()
                         for k, m in mods.items()])
    if not valid.all():
        raise ValueError('nonfinite dictionary')
    if cfg.layer_power:
        # Every layer gets positive gain. Normalize to keep the mean radius fixed.
        n = len(model.model.layers)
        depth = .1 + (torch.arange(1, n + 1, device=device) / n).pow(cfg.layer_power)
        depth /= depth.mean()
        for key, b in basis.items():
            b.mul_(depth[int(key.split('.')[0])])
    return basis


@torch.inference_mode()
def compact(mods, basis, weights, generator=None):
    """Prune zero columns only after fitting against the complete dictionary."""
    if not torch.isfinite(weights).all():
        raise ValueError('nonfinite pilot')
    keep = weights.nonzero().flatten()
    if not len(keep):
        raise ValueError('empty pilot')
    scale = weights[keep]
    for key, mod in mods.items():
        a = mod.A.index_select(0, keep)
        b = basis[key].index_select(1, keep)
        b.mul_(scale)
        if generator is not None:
            Factors(a, b).randomize(generator)
        mod.A, mod.B = a, torch.zeros_like(b)
        basis[key] = b
    return len(keep)


def sketch_frames(mods, width, rank, generator):
    keys = sorted(mods, key=lambda k: (int(k.split('.')[0]), k))
    frames = {}
    for writer in (True, False):
        family = [k for k in keys if is_writer(k) == writer]
        if family:
            frames.update(zip(family, signed_frames(width, rank, len(family), generator)))
    return frames


@torch.inference_mode()
def project(mods, full, frames, weights, generator=None, *, output_rank=0):
    """Always reproject the original dictionary; never compress a previous probe."""
    if weights.ndim != 1 or not (torch.isfinite(weights) & (weights >= 0)).all():
        raise ValueError('invalid sketch weights')
    if output_rank:
        # Here frames is the stack of unweighted B'B matrices, in full's order.
        frames = dict(zip(full, output_frames(frames, weights, output_rank), strict=True))
    else:
        root = weights.sqrt()
    basis = {}
    for key, mod in mods.items():
        if output_rank:
            frame, f = frames[key], full[key]
            left = (frame @ f.a.float()).to(f.a.dtype)
            factors = Factors(left, (f.b.float() * weights) @ frame.T)
        else:
            factors = sketch(full[key], frames[key], root)
        if generator is not None:
            factors.randomize(generator)
        mod.A = factors.a
        mod.B = torch.zeros_like(factors.b, dtype=full[key].b.dtype)
        basis[key] = factors.b
    return basis


@torch.inference_mode()
def calibrate(mods, basis, before, lengths, examples, measure, cfg, generator):
    """Pilot at the final rank. The norm-matched random arm shuffles only after calibration."""
    width = sum(lengths) + len(lengths)
    random = generator if cfg.random else None
    if cfg.sketch_rank:
        full = {k: Factors(m.A, basis[k]) for k, m in mods.items()}
        output_rank = cfg.sketch_rank if getattr(cfg, 'output_sketch', False) else 0
        if output_rank:
            frames = torch.stack([f.b.float().T @ f.b.float() for f in full.values()])
        else:
            rng = torch.Generator(device=before.device).manual_seed(cfg.seed)
            frames = sketch_frames(mods, width, cfg.sketch_rank, rng)

        def compress(w, noise=None):
            return project(mods, full, frames, w, noise, output_rank=output_rank)

        basis = compress(before.new_ones(width))
    after = measure(basis)
    weights = margin_weights(before, after, lengths, examples, cfg.margin)
    if not cfg.sketch_rank:
        rank = compact(mods, basis, weights, random)
        return rank, basis
    if cfg.refine:
        measured = measure(compress(weights))
        weights = margin_weights(before, after, lengths, examples, cfg.margin, measured=measured)
    return cfg.sketch_rank, compress(weights, random)


def schedule(steps, generator, device):
    # Residual writers and internal projections each share a coefficient.
    # The two families move together on every probe, including the random arm.
    d = torch.rand((steps, 2), generator=generator, device=device) * 2 - 1
    d[0] = 1
    d = d.sign() * d.abs().clamp_min(.12)
    d /= d.abs().amax(dim=1, keepdim=True)
    d *= (1 + torch.arange(steps, device=device) // 4).float().reciprocal()[:, None]
    return d


@torch.inference_mode()
def install(mods, basis, weights, internal, *, bypass_zero=False):
    if bypass_zero and not weights.any():
        # Same branch as the original frozen forward, even after a pilot.
        for mod in mods.values():
            mod.enabled = False
            mod.B.zero_()
        return
    multipliers = (weights[0], weights[1] * internal)
    for key, mod in mods.items():
        family = 0 if is_writer(key) else 1
        torch.mul(basis[key], multipliers[family], out=mod.B)
        mod.enabled = True


@torch.inference_mode()
def next_token_kl(head, frozen, current, head_rows):
    """Mean KL(base || candidate). Keep hidden rows, not vocabulary-sized references."""
    if frozen.shape != current.shape or not len(frozen) or head_rows < 1:
        raise ValueError('misaligned or empty guard')
    parts = []
    for a, b in zip(frozen.split(head_rows), current.split(head_rows)):
        p = head(a).float().log_softmax(-1)
        q = head(b).float().log_softmax(-1)
        parts.append((p.exp() * (p - q)).sum(dim=-1).clamp_min(0))
        del p, q
    return torch.cat(parts).mean()


def target_margin(scores, gold):
    correct = scores.gather(1, gold[:, None]).flatten()
    scores.scatter_(1, gold[:, None], -torch.inf)
    return correct - scores.amax(1)


def checked_score(evaluate, mods, mask):
    """Reject a search candidate that leaves any projection inactive on task inputs."""
    for mod in mods.values():
        mod.check_mask = mask
        mod.check = []
    try:
        value = evaluate()
        changed = all(bool(torch.stack(mod.check).all()) for mod in mods.values())
    finally:
        for mod in mods.values():
            mod.check = None
            mod.check_mask = None
    return value if changed else Score(math.inf, math.inf, 0)


@torch.inference_mode()
def pilot_margins(model, batch, counts, head_rows):
    # Keep the paired batch shape for BF16, but skip CE, guard logits and host scores.
    chosen = batch.body(model, counts, 'pilot')[batch.positions]
    return torch.cat([target_margin(model.lm_head(rows).float(), gold)
                      for rows, gold in zip(chosen.split(head_rows), batch.targets.split(head_rows))])


def objective(model, batch, counts, reference, head_rows, phase='probe', hidden=None, margins=None):
    h = batch.body(model, counts, phase) if hidden is None else hidden
    chosen = h[batch.positions]
    loss, errors = [], []
    for lo in range(0, len(chosen), head_rows):
        scores = model.lm_head(chosen[lo:lo + head_rows]).float()
        gold = batch.targets[lo:lo + head_rows]
        loss.append(F.cross_entropy(scores, gold, reduction='sum'))
        errors.append((scores.argmax(-1) != gold).sum())
        if margins is not None:
            margins.append(target_margin(scores, gold))
        del scores
    ctrl = h[batch.last]
    if batch.guard_kl:
        if reference is None:
            reference, drift = ctrl, ctrl.new_zeros((), dtype=torch.float32)
        else:
            drift = next_token_kl(model.lm_head, reference, ctrl, head_rows)
    else:
        ctrl = ctrl.float()
        if reference is None:
            reference = ctrl
        relative = (ctrl - reference).square().sum(1) / reference.square().sum(1).clamp_min(1e-12)
        drift = relative.mean() if len(ctrl) else ctrl.new_zeros(())
    l, d, e = torch.stack((sum(loss) / len(chosen), drift, sum(errors))).tolist()
    return Score(l, d, int(e)), reference


def save(path, mods, rank, alpha):
    blob = {'__rank__': np.array(rank), '__alpha__': np.array(alpha)}
    base_id = getattr(next(iter(mods.values())), 'base_id', None)
    if base_id is not None:
        blob['__base_id__'] = np.array(base_id)
    for key, mod in mods.items():
        for name in ('A', 'B'):
            blob[f'{key}.{name}'] = getattr(mod, name).float().cpu().numpy()
    with path.open('xb') as f:
        np.savez(f, **blob)


@torch.inference_mode()
def reload(path, mods, rank, alpha):
    pending = []
    with np.load(path, allow_pickle=False) as data:
        if '__base_id__' in data and data['__base_id__'].item() != getattr(next(iter(mods.values())), 'base_id', None):
            raise ValueError('adapter and base identity differ')
        if int(data['__rank__']) != rank or float(data['__alpha__']) != alpha:
            raise ValueError('wrong rank or alpha')
        for key, mod in mods.items():
            for name in ('A', 'B'):
                value = torch.from_numpy(data[f'{key}.{name}'])
                dest = getattr(mod, name)
                if value.shape != dest.shape or not value.is_floating_point():
                    raise ValueError(f'invalid factor: {key}.{name}')
                value = value.to(dtype=dest.dtype)
                if not torch.isfinite(value).all():
                    raise ValueError(f'nonfinite factor: {key}.{name}')
                pending.append((dest, value))
    for dest, value in pending:
        dest.copy_(value)
    for mod in mods.values():
        mod.enabled = True


def trace_score(value):
    if not isinstance(value, Score):
        return value
    return {k: v if math.isfinite(v) else None for k, v in asdict(value).items()}


def timestamp():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.inference_mode()
def run(cfg):
    from transformers import AutoTokenizer
    import psutil
    cfg.out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    device = torch.device('cuda')
    torch.cuda.reset_peak_memory_stats()
    train, anchors = rows(cfg.train), rows(cfg.protect)
    independent = rows(cfg.guard_kl) if cfg.guard_kl else None
    check_disjoint(train, anchors, independent or [], *(rows(path) for path in cfg.exclude))
    inputs = dict(train=fingerprint(cfg.train), protect=fingerprint(cfg.protect),
                  exclude=[fingerprint(path) for path in cfg.exclude])
    if cfg.guard_kl:
        inputs['guard_kl'] = fingerprint(cfg.guard_kl)
    tok = AutoTokenizer.from_pretrained(cfg.model, local_files_only=True)
    by_answer = defaultdict(list)
    for row in train:
        by_answer[row['answer']].append(encode(tok, row))
    demos = [encode(tok, dict(prompt='Repeat the following text exactly, without commentary:\n' + answer,
                              answer=answer)) for answer in by_answer]
    groups, demos = training_groups(by_answer, demos, cfg)
    rank = sum(len(d.targets) + 1 for d in demos)
    if rank > cfg.max_rank:
        raise ValueError(f'dictionary needs rank {rank}; cap is {cfg.max_rank}')
    if cfg.sketch_rank > rank:
        raise ValueError(f'sketch rank exceeds dictionary width {rank}')
    n = len(groups[0])
    if any(x.targets != d.targets for group, d in zip(groups, demos) for x in group):
        raise ValueError('misaligned demonstration')
    controls = [encode(tok, dict(prompt=r['prompt'])) for r in anchors]
    guards = guard_examples(tok, controls, independent, cfg.guard_rows)
    task = [x for group in groups for x in group]
    alpha = 2 * rank
    model, mods = zo_nf4.load(cfg.artifact, cfg.model, device, rank, alpha, cfg.backend)
    counts = Counter()
    loaded = timestamp()
    if cfg.control_tokens:
        extend_controls(model, controls, cfg.control_tokens, tok.eos_token_id, counts)
    kv = None if cfg.kv == 'full' else cfg.kv
    batch = Batch(task + guards, device, guard_kl=independent is not None, guard_full=cfg.guard_full,
                  kv=kv, kv_chunk=cfg.kv_chunk)
    controlled = timestamp()
    before = [] if cfg.margin else None
    if cfg.fast_search and (model.training or any(m.enabled for m in mods.values())):
        raise ValueError('baseline reuse requires the frozen model with all adapters disabled')
    hidden = batch.body(model, counts, 'base')
    base, ref = objective(model, batch, counts, None, cfg.head_rows, hidden=hidden, margins=before)
    ready = timestamp()
    readout = prototypes(model, batch, hidden, groups, cfg.competitor, cfg.head_rows, mix_first=cfg.mix_first)
    del hidden
    generator = torch.Generator(device=device).manual_seed(cfg.seed)
    directions = schedule(cfg.steps, generator, device)
    basis = collect(model, mods, groups, demos, controls, cfg, generator, counts, readout)
    fitted = timestamp()
    dictionary_rank = rank
    if cfg.margin:
        def measure(candidate):
            install(mods, candidate, directions[0] * cfg.radius, cfg.internal)
            if cfg.fast_search:
                return pilot_margins(model, batch, counts, cfg.head_rows)
            margins = []
            objective(model, batch, counts, ref, cfg.head_rows, 'pilot', margins=margins)
            return torch.cat(margins)

        rank, basis = calibrate(mods, basis, torch.cat(before), [len(d.targets) for d in demos],
                                n, measure, cfg, generator)
        alpha = 2 * rank  # keep alpha/rank fixed across pilots, search and reload
    prepared = timestamp()

    def apply(point):
        install(mods, basis, point, cfg.internal, bypass_zero=cfg.fast_search)

    causal_mask = batch.task_change_masks(len(task))['causal'] if cfg.search_check else None

    def score():
        evaluate = lambda: objective(model, batch, counts, ref, cfg.head_rows)[0]
        return checked_score(evaluate, mods, causal_mask) if cfg.search_check else evaluate()

    point, zero, best, history = search(score, apply, directions=directions, radius=cfg.radius,
                                        budget=cfg.budget, penalty=cfg.penalty, stop=cfg.stop,
                                        baseline=base if cfg.fast_search else None)
    trained = timestamp()
    if not cfg.fast_search and zero != base:
        raise ValueError(f'zero adapter mismatch: {zero} != {base}')
    report = dict(config={k: v.name if isinstance(v, Path) else v for k, v in vars(cfg).items() if k != 'exclude'},
                  device=torch.cuda.get_device_name(), torch=str(torch.__version__), rank=rank, alpha=alpha,
                  dictionary_rank=dictionary_rank, base_id=model.base_id, input_sha256=inputs,
                  status='accepted' if any(h['accepted'] for h in history) else 'no_update',
                  change_scope='nonpadding training inputs that feed predictions only', optimizer_state_elements=0,
                  adapter_elements=sum(m.A.numel() + m.B.numel() for m in mods.values()),
                  train_rows=len(train), basis_rows=len(task), protect_rows=len(controls),
                  guard_rows=len(guards),
                  guard_positions=len(batch.last) if batch.guard_kl else 0,
                  drift_metric=('next_token_kl_all_positions' if cfg.guard_full else 'next_token_kl')
                  if batch.guard_kl else 'relative_hidden_mse',
                  projection_count=len(mods), layers=len(model.model.layers), kv=cfg.kv, kv_chunk=cfg.kv_chunk,
                  cache_bytes=sum(v.weight_cache.nbytes for v in mods.values() if v.weight_cache is not None),
                  peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                  seconds=dict(load=loaded-start, control=controlled-loaded, base=ready-controlled,
                               basis=fitted-ready, pilot=prepared-fitted, search=trained-prepared,
                               train=trained-ready, update_including_base=trained-loaded),
                  planned_steps=cfg.steps, actual_steps=len(history), accepted=sum(h['accepted'] != 0 for h in history),
                  coefficients=point.tolist(), base=asdict(base), best=asdict(best),
                  trace=[{k: trace_score(v) for k, v in h.items()} for h in history])
    print('search', report['seconds'], base, best, point.tolist(), flush=True)
    if report['accepted']:
        masks = batch.task_change_masks(len(task))
        names = ('causal', 'prompt', 'prediction', 'first')
        check_mask = torch.stack([masks[k] for k in names])
        for mod in mods.values():
            mod.check_mask = check_mask
            mod.check = []
        try:
            verify = objective(model, batch, counts, ref, cfg.head_rows, 'verify')[0]
            active = torch.stack([torch.stack(mod.check).any(0) for mod in mods.values()])
        finally:
            for mod in mods.values():
                mod.check = None
                mod.check_mask = None
        totals = active.sum(0).tolist()
        report['coverage'] = dict(zip(names, totals))
        report['coverage_positions'] = {k: int(masks[k].sum()) for k in names}
        report['coverage_unchanged'] = {
            k: [key for key, row in zip(mods, active.tolist()) if not row[i]]
            for i, k in enumerate(names) if k != 'causal' and totals[i] != len(mods)}
        changed = active[:, names.index('causal')].tolist()
        report['changed'] = sum(changed)
        report['unchanged'] = [k for k, ok in zip(mods, changed) if not ok]
        if not all(changed) or verify != best:
            raise ValueError(f'inactive projection or failed restoration: {report["unchanged"]}, {verify} vs {best}')
        adapter = cfg.out / 'adapter.npz'
        save(adapter, mods, rank, alpha)
        report['adapter_sha256'] = fingerprint(adapter)
        for mod in mods.values():
            mod.A.zero_()
            mod.B.zero_()
        reload(adapter, mods, rank, alpha)
        if objective(model, batch, counts, ref, cfg.head_rows, 'reload')[0] != best:
            raise ValueError('reloaded score differs')
    report['seconds']['verify_save_reload'] = timestamp() - trained
    blocks = list(chunks([x for group in by_answer.values() for x in group], cfg.probe_rows))
    checks = [objective(model, Batch(block, device, kv=kv, kv_chunk=cfg.kv_chunk), counts, None,
                        cfg.head_rows, 'train_eval')[0] for block in blocks]
    masses = [sum(len(x.targets) for x in block) for block in blocks]
    report['train_nll'] = sum(c.loss * n for c, n in zip(checks, masses)) / sum(masses)
    report['train_errors'] = sum(c.errors for c in checks)
    report['train_targets'] = sum(masses)
    report['counts'] = dict(counts)
    report['seconds']['total'] = timestamp() - start
    report['seconds']['through_train'] = trained - start
    report['overall_peak_mib'] = torch.cuda.max_memory_allocated() / 2**20
    report['adapter_bytes'] = (cfg.out / 'adapter.npz').stat().st_size if report['accepted'] else 0
    mem = psutil.Process().memory_info()
    report['rss_mib'] = mem.rss / 2**20
    report['peak_rss_mib'] = getattr(mem, 'peak_wset', 0) / 2**20 or None
    with (cfg.out / 'run.json').open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(cfg.out.name, report['train_nll'], report['train_errors'], report.get('changed', 0),
          report['peak_allocated_mib'], report['seconds']['total'], flush=True)
    return report


def chunks(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for flag in ('model', 'artifact', 'train', 'protect', 'out'):
        ap.add_argument('--' + flag, type=Path, required=True)
    ap.add_argument('--exclude', type=Path, action='append', default=[], help='prompt overlap checks only')
    ap.add_argument('--guard-kl', type=Path, metavar='JSONL',
                    help='separate unlabeled prompts for search only; --budget caps mean next-token KL(base || candidate)')
    ap.add_argument('--guard-full', action='store_true',
                    help='with --guard-kl, measure all non-template prompt positions instead of only the final token')
    ap.add_argument('--backend', choices=('cache', 'fused', 'stream', 'stream-triton'), default='fused',
                    help='stream decodes one projection at a time; stream-triton uses a CUDA Triton decoder')
    ap.add_argument('--kv', choices=('full', 'bf16', 'int8'), default='full',
                    help='full: one forward with BF16 K/V; bf16: chunked prefill with a BF16 cache; '
                         'int8: chunked prefill storing 8-bit K/V (the 125B target condition)')
    ap.add_argument('--kv-chunk', type=int, default=64, metavar='TOKENS', help='prefill chunk size for --kv')
    ap.add_argument('--fast-search', action='store_true',
                    help='reuse the frozen baseline and compute only margins during pilots')
    ap.add_argument('--search-check', action='store_true',
                    help='reject search endpoints that leave a projection unchanged on causal training inputs')
    ap.add_argument('--mix-first', action='store_true',
                    help='contrast the first answer token with equal parts group mean and base rival; '
                         '--competitor still applies to later tokens')
    ap.add_argument('--random', action='store_true')
    grouping = ap.add_mutually_exclusive_group()
    grouping.add_argument('--diverse', action='store_true', help='farthest-first prompt coverage per answer')
    grouping.add_argument('--per-prompt', action='store_true',
                          help='one key set per training row; ignores --examples, still subject to --max-rank')
    ap.add_argument('--sketch-rank', type=int, default=0, help='balanced signed sketch per projection (0: off)')
    ap.add_argument('--output-sketch', action='store_true',
                    help='compress the weighted output dictionary instead of using signed frames')
    ap.add_argument('--refine', action='store_true', help='measure the weighted sketch for a second correction')
    control = ap.add_mutually_exclusive_group()
    control.add_argument('--control-tokens', type=int, default=0, help='generate this many base tokens per control')
    control.add_argument('--control-tail', type=int, default=0, help='also protect the last N control prompt positions')
    ap.add_argument('--control-spread', type=int, default=0,
                    help='also protect N evenly spaced points in each unlabeled user message')
    ap.add_argument('--margin', type=float, default=0., help='calibrate columns with one forward pilot (0: off)')
    ap.add_argument('--layer-power', type=float, default=0., help='smooth depth weighting with a positive floor')
    ap.add_argument('--seed', type=int, default=1)
    for flag, value in [('steps', 6), ('examples', 16), ('probe-rows', 8), ('guard-rows', 8),
                        ('head-rows', 64), ('max-rank', 128), ('ridge', .005), ('gain', 3.), ('competitor', .3),
                        ('radius', .032), ('internal', .5), ('budget', .012), ('penalty', 2.), ('stop', .05)]:
        ap.add_argument('--' + flag, type=type(value), default=value)
    cfg = ap.parse_args(argv)
    if cfg.control_spread and cfg.control_tokens:
        ap.error('--control-spread cannot add positions to --control-tokens, which covers the whole prompt')
    if cfg.guard_full and not cfg.guard_kl:
        ap.error('--guard-full needs --guard-kl')
    if cfg.sketch_rank and not cfg.margin:
        ap.error('--sketch-rank requires --margin')
    if cfg.output_sketch and not cfg.sketch_rank:
        ap.error('--output-sketch requires --sketch-rank')
    if cfg.refine and not cfg.sketch_rank:
        ap.error('--refine requires --sketch-rank')
    optional = {'seed', 'stop', 'penalty', 'gain', 'budget', 'competitor',
                'control_tokens', 'control_tail', 'control_spread', 'margin', 'layer_power', 'sketch_rank'}
    for k, v in vars(cfg).items():
        if type(v) in (int, float) and (not math.isfinite(v) or v < 0 or (not v and k not in optional)):
            ap.error(f'invalid {k}')
    return cfg


if __name__ == '__main__':
    run(parse())
