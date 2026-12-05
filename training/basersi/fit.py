"""拟合：加权岭回归 + 降秩 → LoRA (A, B)。纯张量运算，不依赖任何模型。

这一步是 BaseRSI 的 ReKey 在 LoRA 挂点上的等价物（为什么需要第三条训练方式见包说明
`training/basersi/__init__.py`）：MeZO 在 2.7M 维里随机走，4000 步的位移里只有 0.2% 是
有效分量；这里同一层只解**一次**线性方程，把「这一层还差多少」写进 rank 个方向。

什么在模型之外（所以能单测）：目标函数、λ 的选法、降秩、(A, B) 的分解、npz 键名。
什么不在：特征的采集、目标 gap 的计算 —— 都在 `inner.py` 里。
"""

from __future__ import annotations

import torch


def ridge_lowrank(Xp: torch.Tensor, Yp: torch.Tensor, groups_null: list[tuple[torch.Tensor, float]],
                  *, rank: int, lambdas=(0.03, 0.3, 3.0), Xv=None, Yv=None) -> dict:
    """域内响应位置 (Xp, Yp) 拟合目标、若干组零目标样本 `groups_null`（每组给定总权重）。

    目标函数（W: D→H，无截距 —— LoRA 没有偏置）：

        w_p/Np · Σ‖Yp − Xp W‖²  +  Σ_g w_g/N_g · Σ‖Xg W‖²  +  λ·mean(diag G)·‖W‖²

    w_p = 1 − Σ w_g。无截距是刻意的：ΔW = B·A 只有这一种形式，引擎的 LoRA 也没有偏置。
    解出满秩 W 后按「域内拟合输出 Xp·W 的主右奇异向量 V」降到 rank r：Wr = W·V·Vᵀ，
    于是 ΔW = Wrᵀ = V·(W·V)ᵀ = B·A，B = V（H×r）、A = (W·V)ᵀ（r×D）。

    λ 按**留出** (Xv, Yv) 的 explained（1 − ‖Yv − Xv·Wr‖²/‖Yv‖²）选，与 BaseRSI 的 fit 同一做法；
    没给留出集时用域内样本的 in-sample explained（会偏乐观，只在冒烟时用）。

    返回 A、B 均为 float32；`d_fro` = ‖B·A‖_F，与总表里 MeZO 的 ‖ΔW‖ 同一口径。
    """
    if Xp.dim() != 2 or Yp.dim() != 2 or Xp.shape[0] != Yp.shape[0]:
        raise ValueError(f"Xp/Yp 形状不对：{tuple(Xp.shape)} / {tuple(Yp.shape)}")
    D = Xp.shape[1]
    dev = Xp.device
    Xp64, Yp64 = Xp.double(), Yp.double()
    nulls = [(X.double(), float(w)) for X, w in groups_null if X is not None and X.shape[0] > 0]
    w_null = sum(w for _, w in nulls)
    if not (0.0 <= w_null < 1.0):
        raise ValueError(f"零目标各组总权重 {w_null} 必须落在 [0, 1)（域内样本要有权重）")
    wp = (1.0 - w_null) / max(1, Xp64.shape[0])
    G = wp * (Xp64.T @ Xp64)
    for Xg, wg in nulls:
        G = G + (wg / Xg.shape[0]) * (Xg.T @ Xg)
    C = wp * (Xp64.T @ Yp64)
    eye = torch.eye(D, dtype=torch.float64, device=dev)
    scale = float(G.diagonal().mean())
    if not scale > 0:
        raise ValueError("特征全零：Gram 对角均值为 0，回归没有意义（检查特征采集）")
    has_val = Xv is not None and Yv is not None and Xv.shape[0] > 0
    Xv64, Yv64 = (Xv.double(), Yv.double()) if has_val else (Xp64, Yp64)
    tot = float(Yv64.pow(2).sum())
    best = None
    for lam in lambdas:
        W = torch.linalg.solve(G + lam * scale * eye, C)          # D×H
        fitted = Xp64 @ W                                          # Np×H
        # 降秩：取域内拟合输出的主方向（与原文 output_directions 同义）
        _, _, Vh = torch.linalg.svd(fitted, full_matrices=False)
        V = Vh[:rank].T                                            # H×r
        A = (W @ V).T.contiguous()                                 # r×D
        B = V.contiguous()                                         # H×r
        expl = 1.0 - float((Yv64 - Xv64 @ A.T @ B.T).pow(2).sum()) / max(tot, 1e-9)
        if best is None or expl > best[0]:
            best = (expl, float(lam), A, B)
    expl, lam, A, B = best
    # 零目标样本上的漏能：‖X·ΔW‖² 相对域内输出的能量（越小越「只在该动的地方动」）
    leak = 0.0
    for Xg, _ in nulls:
        leak += float((Xg.double() @ A.T @ B.T).pow(2).sum())
    sig = float((Xv64 @ A.T @ B.T).pow(2).sum())
    return {"A": A.float(), "B": B.float(), "lam": lam, "explained": expl,
            "d_fro": float((B.double() @ A.double()).norm()), "leak_ratio": leak / max(sig, 1e-9),
            "n_pos": int(Xp.shape[0]), "n_null": int(sum(Xg.shape[0] for Xg, _ in nulls))}


def to_npz(theta: dict[int, dict[str, tuple["np.ndarray", "np.ndarray"]]], *, rank: int, alpha: float) -> dict:
    """θ（层 → 挂点 → (A, B)）→ MeZO npz 的键名约定：`a_<层>_<挂点>` / `b_<层>_<挂点>`。

    与 `mezo/torch_mezo.apply_npz`、`eval_unified._torch_arm` 同一份格式，所以统一考场
    不需要知道这条臂是哪种训练方式产出来的。"""
    import numpy as np

    out = {"layers": np.array(sorted(theta), dtype=np.int64),
           "rank": np.array(int(rank), dtype=np.int64), "alpha": np.array(float(alpha), dtype=np.float64)}
    for l, projs in theta.items():
        for w, (a, b) in projs.items():
            out[f"a_{l}_{w}"] = np.asarray(a, dtype=np.float32)
            out[f"b_{l}_{w}"] = np.asarray(b, dtype=np.float32)
    return out
