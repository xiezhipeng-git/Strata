"""`training/basersi/fit.py`（定向回归写入器的拟合核）单测。

设计不变量（`fit.ridge_lowrank` 是纯张量运算，能在 CPU 上合成数据验证）：
  1. **域内可拟**：真实存在一个 rank r 的 W 生成 Y=X·W 时，岭回归选出的 λ、
     降秩后的 (A,B) 在留出集上 explained 接近 1；
  2. **域外可控**：同一 (A,B) 在零目标样本上的输出能量（漏能）显著小于域内信号
     —— 这是「无害护栏」的机制，坏一步就等于把域外题的输出改了；
  3. **npz 键名与 MeZO 同一份约定**：`a_<层>_<挂点>` / `b_<层>_<挂点>`，
     统一考场 `_torch_arm` 不用知道这条臂是谁产的。
"""

from __future__ import annotations

import pathlib as _p
import sys as _s

import numpy as np
import pytest
import torch

_ROOT = _p.Path(__file__).resolve().parents[1]
for _d in (_ROOT / "basersi",):
    if str(_d) not in _s.path:
        _s.path.insert(0, str(_d))

import fit  # noqa: E402


def _synthetic(seed=0, n=256, d=64, h=32, r=8, n_null=96, noise=0.01):
    """合成一个「真有低秩写入」且约束自洽的场景：Y = X·W + ε，域外组目标 0。

    域外输入必须取自 W 列空间的**零空间**（行向量 ⊥ W 的所有列）：真实管线里
    「理想写入本来就不动域外位置」，零目标约束与域内目标是同一个真值的两面。
    若域外样本与真值写入不一致（随机方向），岭回归会忠实折中——那是测试设计错，
    不是拟合错（第一次写这测试时就犯过，留注释防再犯）。
    """
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(d, r, generator=g) @ torch.randn(r, h, generator=g) / (r ** 0.5)
    # W 是 d×h、真秩 r：取其 rank-r 左奇异基 U（d×r）作列空间。
    # 补空间用投影 P = I − U·Uᵀ 的特征向量取——随机 QR 出来的子空间**不是**正交补
    # （第一次写时就犯过：Xn·W 能量 1.7e5，约束根本不自洽）。
    U, _, _ = torch.linalg.svd(W, full_matrices=False)
    U = U[:, :r]
    P = torch.eye(d) - U @ U.T
    vals, Vp = torch.linalg.eigh(P)                          # 特征值**升序**
    Qn = Vp[:, vals > 0.5]                                   # 特征值 1 的子空间 = 严格补
    Xp = torch.randn(n, r, generator=g) @ U.T               # 域内：混有列空间分量
    Xp = Xp + 0.5 * torch.randn(n, d - r, generator=g) @ Qn.T
    Xv = torch.randn(64, r, generator=g) @ U.T + 0.5 * torch.randn(64, d - r, generator=g) @ Qn.T
    Xn = torch.randn(n_null, d - r, generator=g) @ Qn.T     # 域外：纯补空间 ⇒ X·W = 0
    Yp = Xp @ W + noise * torch.randn(n, h, generator=g)
    Yv = Xv @ W + noise * torch.randn(64, h, generator=g)
    return Xp, Yp, Xn, Xv, Yv, W


def test_recovers_lowrank_on_heldout():
    """域内可拟：留出 explained 必须接近 1（λ 扫描自动选对）。"""
    Xp, Yp, Xn, Xv, Yv, _ = _synthetic()
    res = fit.ridge_lowrank(Xp, Yp, [(Xn, 0.2)], rank=8, Xv=Xv, Yv=Yv)
    assert res["explained"] > 0.9, f"explained={res['explained']:.3f}"
    assert res["A"].dtype == torch.float32 and res["B"].dtype == torch.float32
    # ΔW = B·A 的形状：(H×r)·(r×D) → H×D
    dW = res["B"] @ res["A"]
    assert dW.shape == (32, 64)


def test_null_leak_stays_below_signal():
    """域外可控：零目标组上的输出能量必须远小于域内信号能量。"""
    Xp, Yp, Xn, Xv, Yv, _ = _synthetic()
    res = fit.ridge_lowrank(Xp, Yp, [(Xn, 0.5)], rank=8, Xv=Xv, Yv=Yv)
    assert res["leak_ratio"] < 0.2, f"leak_ratio={res['leak_ratio']:.3f}"


def test_rank_truncation_limits_capacity():
    """真秩 8、只给 rank 2 ⇒ 拟合不完整但仍是稳定回归（explained 掉、不爆）。"""
    Xp, Yp, Xn, Xv, Yv, _ = _synthetic()
    res = fit.ridge_lowrank(Xp, Yp, [(Xn, 0.2)], rank=2, Xv=Xv, Yv=Yv)
    assert 0.3 < res["explained"] < 0.98


def test_null_weight_bounds_and_zero_features_rejected():
    """权重越界 / 特征全零要在拟合前就报错，不能带病出解。"""
    Xp, Yp, Xn, Xv, Yv, _ = _synthetic()
    with pytest.raises(ValueError):
        fit.ridge_lowrank(Xp, Yp, [(Xn, 1.0)], rank=8)          # w_null ≥ 1
    with pytest.raises(ValueError):
        fit.ridge_lowrank(torch.zeros(8, 64), torch.zeros(8, 32), [], rank=8)


def test_to_npz_key_convention_matches_mezo():
    """θ → npz 的键名必须与 mezo/torch_mezo.apply_npz、eval_unified._torch_arm 同一份。"""
    theta = {3: {"mlp.down_proj": (np.zeros((8, 64), np.float32), np.zeros((32, 8), np.float32))}}
    z = fit.to_npz(theta, rank=8, alpha=16.0)
    assert int(z["layers"][0]) == 3 and int(z["rank"]) == 8 and float(z["alpha"]) == 16.0
    assert "a_3_mlp.down_proj" in z and "b_3_mlp.down_proj" in z
    assert z["a_3_mlp.down_proj"].shape == (8, 64) and z["b_3_mlp.down_proj"].shape == (32, 8)
    assert z["a_3_mlp.down_proj"].dtype == np.float32
