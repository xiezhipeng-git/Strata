"""Prepare or load a standalone Qwen3.5-0.8B NF4 artifact for the forward-only bench."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys

import torch
from torch import nn
import torch.nn.functional as F

BACKWARD = str(Path(__file__).resolve().parents[1] / 'backward')
if BACKWARD not in sys.path:
    sys.path.insert(0, BACKWARD)


@torch.inference_mode()
def prepare(weights: Path, out: Path, chunk_rows: int = 128):
    """Stream a local single-file checkpoint on CPU. Only a final manifest is loadable."""
    from safetensors import safe_open
    from nf4 import quantize

    if chunk_rows < 1:
        raise ValueError('chunk_rows must be positive')
    if out.exists():
        raise FileExistsError(out)
    records = []
    with safe_open(weights, framework='pt', device='cpu') as src:
        # File order, not lexical name order: base_id includes the sequence of records.
        for name in src.offset_keys():
            view = src.get_slice(name)
            shape, dtype = view.get_shape(), view.get_dtype()
            if dtype not in ('BF16', 'F32') or not shape or min(shape) <= 0:
                raise ValueError(f'unsupported source tensor: {name}')
            linear = (name.startswith('model.language_model.layers.') and name.endswith('.weight')
                      and len(shape) == 2 and shape[1] % 64 == 0)
            rec = dict(name=name, shape=shape, dtype=dtype)
            stem = f'tensors/{len(records):04d}'
            if linear:
                rec.update(kind='nf4_linear_weight', blocksize=64, packed_file=stem + '.u8',
                           scales_file=stem + '.bf16')
            else:
                rec.update(kind='raw_tensor', file=stem + '.bin')
            records.append(rec)
        if sum(r['kind'] == 'nf4_linear_weight' for r in records) != 186:
            raise ValueError('expected 186 text projections in one Qwen3.5-0.8B checkpoint')
        out.mkdir(parents=True, exist_ok=False)
        (out / 'tensors').mkdir()
        for rec in records:
            view = src.get_slice(rec['name'])
            if rec['kind'] == 'raw_tensor':
                with (out / rec['file']).open('xb') as raw:
                    for i in range(0, rec['shape'][0], chunk_rows):
                        raw.write(view[i:i + chunk_rows].contiguous().view(torch.uint8).numpy())
            else:
                with (out / rec['packed_file']).open('xb') as codes, (out / rec['scales_file']).open('xb') as scales:
                    for i in range(0, rec['shape'][0], chunk_rows):
                        packed, scale = quantize(view[i:i + chunk_rows], 64)
                        codes.write(packed.numpy())
                        scales.write(scale.view(torch.uint8).numpy())
    with weights.open('rb') as stream:
        source = dict(sha256=hashlib.file_digest(stream, 'sha256').hexdigest())
    codec = dict(blocksize=64, low_nibble_first=True, scale_dtype='BF16', double_quant=False)
    manifest = dict(schema='strata-nf4-standalone-directory-v1', source=source,
                    conversion=codec, tensors=records)
    with (out / 'manifest.json').open('x', encoding='utf-8') as stream:
        json.dump(manifest, stream, indent=2)
    return manifest


@torch.inference_mode()
def stream_linear(x, packed, scales, *, tile_elements=2**21):
    """Bound decoder scratch, then use the same GEMM shape as the cached reference.

    Tiling the GEMM as well can change BF16 accumulation. Only one projection's
    decoded weight is live and it is released before the next projection.
    """
    from nf4 import dequantize
    width = 2 * packed.shape[1]
    rows = max(1, tile_elements // width)
    if len(packed) <= rows:
        return F.linear(x, dequantize(packed, scales, (len(packed), width)))
    weight = x.new_empty(len(packed), width)
    for start in range(0, len(packed), rows):
        stop = min(start + rows, len(packed))
        weight[start:stop].copy_(dequantize(packed[start:stop], scales[start:stop], (stop - start, width)))
    return F.linear(x, weight)


class Projection(nn.Module):
    def __init__(self, packed, scales, rank, alpha, backend):
        super().__init__()
        self.out_features, half = packed.shape
        self.in_features = 2 * half
        self.scale = alpha / rank
        self.register_buffer('packed', packed)
        self.register_buffer('scales', scales)
        self.register_buffer('A', scales.new_zeros(rank, self.in_features))
        self.register_buffer('B', scales.new_zeros(self.out_features, rank))
        self.backend = backend
        self.weight_cache = None
        self.enabled = False
        self.check = None
        self.check_mask = None

    def forward(self, x):
        flat = x.reshape(-1, self.in_features)
        if self.backend == 'fused':
            from nf4_fused import fused_nf4_linear
            y = fused_nf4_linear(flat, self.packed, self.scales)
        elif self.backend == 'stream':
            y = stream_linear(flat, self.packed, self.scales)
        elif self.backend == 'stream-triton':
            from zo_nf4_triton import decode
            y = F.linear(flat, decode(self.packed, self.scales))
        else:
            if self.weight_cache is None:
                from nf4 import dequantize
                self.weight_cache = dequantize(self.packed, self.scales,
                                               (self.out_features, self.in_features))
            y = F.linear(flat, self.weight_cache)
        if self.enabled:
            delta = F.linear(F.linear(flat, self.A), self.B) * self.scale
            z = y + delta
            if self.check is not None:
                # Active wherever the adapter output is nonzero. Whether y + delta rounds to a different
                # BF16 value is a lottery once delta is far below y's resolution.
                changed = (delta != 0).any(1)
                finite = torch.isfinite(z).all(1) & torch.isfinite(y).all(1)
                if self.check_mask is None:
                    self.check.append(changed.any() & finite.all())
                else:
                    mask = self.check_mask.bool()
                    if mask.shape[-1] != len(changed) or mask.ndim not in (1, 2):
                        raise ValueError('misaligned projection check mask')
                    shapes = mask.ndim
                    mask = mask.reshape(-1, len(changed))
                    changed = changed[None, :] & mask
                    finite = finite[None, :] | ~mask
                    verdict = changed.any(1) & finite.all(1)
                    self.check.append(verdict[0] if shapes == 1 else verdict)
            y = z
        return y.view(*x.shape[:-1], self.out_features)


def tensor(root, name, shape, dtype, device, digest):
    path = (root / name).resolve()
    if not path.is_relative_to(root) or path.stat().st_size != math.prod(shape) * dtype.itemsize:
        raise ValueError(f'invalid tensor: {name}')
    data = torch.from_file(str(path), size=math.prod(shape), dtype=dtype)
    digest.update(data.view(torch.uint8).numpy())
    return data.view(shape).to(device)


def load(artifact: Path, model_dir: Path, device, rank, alpha, backend):
    """Start on meta; never construct the dense model on the CPU or GPU."""
    from transformers import AutoConfig, Qwen3_5ForCausalLM
    root = artifact.resolve()
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    if (manifest['schema'] != 'strata-nf4-standalone-directory-v1'
            or backend not in ('cache', 'fused', 'stream', 'stream-triton')):
        raise ValueError('unsupported artifact or NF4 backend')
    cfg = AutoConfig.from_pretrained(model_dir, local_files_only=True).text_config
    if not cfg.tie_word_embeddings:
        raise ValueError('expected a tied text head')
    codec = manifest['conversion']
    if (codec['blocksize'] != 64 or not codec['low_nibble_first'] or codec['double_quant']
            or codec['scale_dtype'] != 'BF16'):
        raise ValueError('incompatible NF4 storage')
    # Bind tensor contents to their names, not to machine-specific paths.
    digest = hashlib.sha256(b'Qwen3.5-0.8B/NF4-64/BF16-raw-rope/v1')
    for filename in ('config.json', 'tokenizer_config.json', 'tokenizer.json', 'chat_template.jinja',
                     'vocab.json', 'merges.txt', 'added_tokens.json', 'special_tokens_map.json'):
        path = model_dir / filename
        if path.is_file():
            with path.open('rb') as stream:
                digest.update(filename.encode())
                digest.update(hashlib.file_digest(stream, 'sha256').digest())
    with torch.device('meta'):
        model = Qwen3_5ForCausalLM(cfg)
    model.config._attn_implementation = 'eager'
    # Match the historical BP/ZO base: its whole-model BF16 cast includes RoPE
    # and the F32 DeltaNet A_log and norm parameters restored below.
    model.model.rotary_emb = type(model.model.rotary_emb)(cfg).to(device, torch.bfloat16)
    expected = {k: tuple(v.weight.shape) for k, v in model.model.layers.named_modules()
                if isinstance(v, nn.Linear)}
    if len(model.model.layers) != 24 or len(expected) != 186:
        raise ValueError('expected the 24-layer, 186-projection Qwen3.5-0.8B text model')
    mods = {}
    for rec in manifest['tensors']:
        name = rec['name'].replace('model.language_model.', 'model.', 1)
        if name.startswith(('model.visual.', 'mtp.')) and rec['kind'] == 'raw_tensor':
            continue
        path, _, attr = name.rpartition('.')
        parent = model.get_submodule(path)
        shape = tuple(rec['shape'])
        digest.update(json.dumps([name, rec['kind'], shape, rec['dtype']]).encode())
        if rec['kind'] == 'raw_tensor':
            param = getattr(parent, attr)
            if not param.is_meta or tuple(param.shape) != shape:
                raise ValueError(f'duplicate or mismatched parameter: {name}')
            dtype = {'BF16': torch.bfloat16, 'F32': torch.float32}[rec['dtype']]
            value = tensor(root, rec['file'], shape, dtype, device, digest).bfloat16()
            setattr(parent, attr, nn.Parameter(value, requires_grad=False))
        elif rec['kind'] == 'nf4_linear_weight':
            key = path.removeprefix('model.layers.')
            if (expected.get(key) != shape or key in mods or attr != 'weight'
                    or rec['blocksize'] != 64 or shape[1] % 64):
                raise ValueError(f'invalid NF4 projection: {name}')
            o, i = shape
            packed = tensor(root, rec['packed_file'], (o, i // 2), torch.uint8, device, digest)
            scales = tensor(root, rec['scales_file'], (o, i // 64), torch.bfloat16, device, digest)
            mods[key] = Projection(packed, scales, rank, alpha, backend)
            model.set_submodule(path, mods[key])
        else:
            raise ValueError(f'unknown record: {name}')
    model.lm_head.weight = model.model.embed_tokens.weight
    if mods.keys() != expected.keys() or any(v.is_meta for v in (*model.parameters(), *model.buffers())):
        raise ValueError('incomplete text model')
    model.base_id = digest.hexdigest()
    for mod in mods.values():
        mod.base_id = model.base_id
    return model.eval(), mods


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True, help='local single-file safetensors checkpoint')
    parser.add_argument('--out', type=Path, required=True, help='new directory, never overwritten')
    args = parser.parse_args()
    torch.set_num_threads(4)
    report = prepare(args.weights, args.out)
    print(len(report['tensors']), 'records, source SHA-256:', report['source']['sha256'])
