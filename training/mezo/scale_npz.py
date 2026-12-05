"""把一条 MeZO 臂的位移整体缩放 k 倍，写出新的 npz。

为什么这是「位移大小」这个轴的干净扫描：
  零阶从 θ₀ = B = 0 起步（LoRA 的 A 随机、B 零初始化），所以 θ_T 本身就是整段位移
  ‖θ_T − θ₀‖。`θ_k = θ₀ + k·(θ_T − θ₀) = k·θ_T` ⇒ **只把 B 乘 k**，A/alpha/rank 一律不动。
  LoRA 的 ΔW = s·B·A ⇒ ΔW 恰好缩 k 倍，等于「同一个方向、走 k 倍远」。

为什么必须在产物上做而不能靠调 cap 重训：
  重训是另一条随机路径（方向不同），比的不是「远近」；而这里 k=1 与 k=0.1 是**同一条直线**
  上的点，因此 sud4(k) 与 id20(k) 是可比的单调曲线 —— 交点存在与否能一次性判定，
  不必再猜 cap/tol/步数。这也是容差阶梯读不出交点的原因：它在轨迹层面筛（每条臂是
  不同的随机路径），而这里是同一方向的连续缩放。

用法：
    python scale_npz.py <in.npz> <out_prefix> k1 [k2 ...]
    → 写 <out_prefix>.k<k>.npz
"""

from __future__ import annotations

import pathlib as _p
import sys

import numpy as np


def main() -> int:
    if len(sys.argv) < 4:
        print(__doc__)
        return 2
    src, prefix = sys.argv[1], sys.argv[2]
    ks = [float(x) for x in sys.argv[3:]]

    with np.load(src, allow_pickle=True) as z:      # with：Windows 上惰性句柄会锁住文件
        data = {k: z[k] for k in z.files}
    layers = [int(x) for x in data["layers"]]
    alpha, rank = float(data["alpha"]), int(data["rank"])

    # 只动 B（= 位移方向本身）；A 是零阶从未更新的随机初始化，缩它就是改方向
    n_b = sum(1 for k in data if k.startswith("b_"))
    print(f"{src}: {len(layers)} 层 {len(data)} 个键（{n_b} 个 B）；alpha {alpha:g} rank {rank}")
    for k in ks:
        out = dict(data)
        for key in list(out):
            if key.startswith("b_"):
                out[key] = (out[key].astype(np.float32) * np.float32(k))
        dst = f"{prefix}.k{k:g}.npz"
        _p.Path(dst).parent.mkdir(parents=True, exist_ok=True)
        np.savez(dst, **out)
        nb = float(np.sqrt(sum(float(np.sum(v.astype(np.float64) ** 2))
                               for kk, v in out.items() if kk.startswith("b_"))))
        print(f"  k={k:<6g} → {dst}   ‖B‖ {nb:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
