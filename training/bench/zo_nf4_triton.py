"""Optional single-pass NF4 decoder for the stream-triton benchmark backend."""
from functools import lru_cache

import torch
import triton
import triton.language as tl


@triton.jit
def _unpack(packed, scales, code, weight, n_bytes, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < n_bytes
    pair = tl.load(packed + i, mask=valid, other=0)
    scale = tl.load(scales + i // 32, mask=valid, other=0.).to(tl.float32)
    lo = tl.load(code + (pair & 15)) * scale
    hi = tl.load(code + (pair >> 4)) * scale
    tl.store(weight + 2 * i, lo.to(tl.bfloat16), mask=valid)
    tl.store(weight + 2 * i + 1, hi.to(tl.bfloat16), mask=valid)


@lru_cache(maxsize=None)
def _code(device):
    from nf4 import NF4_CODE
    return NF4_CODE.to(device=device, dtype=torch.float32).contiguous()


def decode(packed, scales):
    """Decode one contiguous NF4-64 projection. Never cache the dense result."""
    if (packed.ndim != 2 or not packed.is_cuda or packed.device != scales.device
            or packed.dtype != torch.uint8 or scales.dtype != torch.bfloat16
            or not packed.is_contiguous() or not scales.is_contiguous()
            or packed.shape[1] % 32 or scales.shape != (len(packed), packed.shape[1] // 32)
            or not 0 < packed.numel() < 2**30):
        raise ValueError('expected contiguous CUDA NF4-64 codes and BF16 scales')
    block = 1024
    with torch.cuda.device(packed.device):
        weight = scales.new_empty(len(packed), 2 * packed.shape[1])
        _unpack[(triton.cdiv(packed.numel(), block),)](
            packed, scales, _code(packed.device), weight, packed.numel(), BLOCK=block)
    return weight
