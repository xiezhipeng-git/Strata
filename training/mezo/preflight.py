"""零阶预检 —— 在花掉一小时 GPU 之前，先回答「这条路跑不跑得完」。

两件工具，都只用已经量出来的规律，不引入新假设：

1. **几何先验**（`prior`）：给定绝对步长上限、‖θ₀‖、每步方向数与行数，估「未饱和段」
   的 Δlogp 斜率与到翻口要多少步。用来在启动时就把「同一个 cap 在不同几何下不是同一件事」
   说清楚（`--zo-step-max` 是绝对值，‖θ₀‖ 随 √d 涨）。
2. **在线投影**（`project`）：训练中每 `--eval-every` 读一次 probe logp，用已有读数做
   最小二乘斜率，外推到 `--steps`，判「够 / 不够 / 白跑」。这是预检的主判据 ——
   先验只对未饱和段有效，而**在线读数是实测**，饱和、平台、跑偏都会自己显形。

## 依据（全部来自 2026-12-03 / 12-04 的实测表，误差棒照抄）

斜率与**相对步长**（cap/‖θ₀‖）同阶线性，系数 c = Δlogp 斜率 ÷ 相对步长：

| 臂 | d | dirs×rows | 相对步长 | 斜率 nats/步 | c |
|---|---|---|---|---|---|
| 0.8B `small_mezo_v4` | 127,104 | 1×1 | 6.7e-3 | 0.0030 | 0.45 |
| 0.8B `aim_cap048` | 127,104 | 1×1 | 1.07e-2 | 0.0053 | 0.50 |
| 0.8B `aim_cap10`（4000 步单行） | 127,104 | 1×1 | 2.24e-2 | 0.0090 | 0.40 |
| 0.8B `aim_d4` | 127,104 | 4×1 | 6.7e-3 | 0.0056 | 0.42（÷√4） |
| 35B `head_v4` | 69,632 | 1×1 | 1.06e-2 | 0.0097 | 0.92 |

⇒ `c ∈ [0.40, 0.92]`，先验按 0.45（保守）报下界、0.9 报上界；方差买得到（dirs 1→4 斜率
×1.85 ≈ √4），所以斜率 ∝ √(dirs·rows)。

**先验会高估全批臂**：0.8B 全批（dirs2 × rows21，rel 2.24e-2）实测 4000 步 Δlogp +45
（CE 0.224），平均斜率 0.0113，而先验给 0.45×2.24e-2×√42 = 0.065（高 5.8×）——
因为它**撞到了饱和**（logp 从 −50.9 最多到 −5.7）。所以：

* 先验只用来判「步长是不是小到必然白跑」（下界都够不到 ⇒ 白跑）；
* 「够不够翻口」必须看在线投影，而且投影值要**截到翻口门槛**，不许按线性外推吹大。

翻口门槛（Δlogp）：0.8B 上 +30 nats 时 id20 还在 1/20，+45（CE 0.224）时 18/20；
35B `head_v4` 是 +38.65（CE 0.285）⇒ 门槛取 30（保守）/ 38（35B 口径）。
**logp 到了不等于翻口** —— 同几何下 CE 1.58（Δlogp 很大）也能 id20 0/20，
所以预检只判「有没有希望」，翻没翻仍然只能由生成判据说（见 `common/evalgen.py`）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# 翻口门槛（Δlogp，nats）。30 = 0.8B 的保守线，38 = 35B head_v4 的实测线。
FLIP_LO = 30.0
FLIP_HI = 38.0

# 斜率系数 c 的下界/上界（见模块 docstring 的表）。
C_LO = 0.45
C_HI = 0.90


def rel_step(cap_abs: float, theta0_norm: float) -> float:
    """相对步长 = 绝对上限 ÷ ‖θ₀‖。

    `--zo-step-max` 是**绝对**位移上限，而 ‖θ₀‖（LoRA 的 A 随机基，B=0）随 √d 涨：
    35B 末 2 层 2.82、全 48 层 13.86。同一个 0.03 在全层上只有末 2 层的 1/5 ——
    2026-12-04 的 `fl35_out` 就是这样白跑了 4000 步（Δlogp 只 +11.1）。
    """
    if theta0_norm <= 0:
        raise ValueError(f"theta0_norm 必须 > 0（收到 {theta0_norm}）")
    return float(cap_abs) / float(theta0_norm)


def prior_slope(rel: float, dirs: int = 1, rows: int = 1, c: float = C_LO) -> float:
    """未饱和段的 Δlogp 斜率（nats/步）= c · rel · √(dirs·rows)。"""
    if rel <= 0:
        raise ValueError(f"rel 必须 > 0（收到 {rel}）")
    if dirs < 1 or rows < 1:
        raise ValueError(f"dirs/rows 必须 ≥ 1（收到 {dirs}/{rows}）")
    return float(c) * float(rel) * math.sqrt(float(dirs) * float(rows))


def prior(rel: float, dirs: int = 1, rows: int = 1, target: float = FLIP_LO) -> dict:
    """几何先验：斜率区间、到翻口要的步数、要花多少次前向。

    前向次数 = 步数 × dirs × rows × 2（两点估计；`--zo-one-point` 减半）。
    torch 后端把 rows 拼成一次前向（`torch_mezo.score_batch`），所以**行数在 torch 后端
    几乎免费**，引擎后端每行是一次 SCORE —— 这两条的代价模型不同，这里只报前向次数，
    墙钟由调用方按自己的每次前向耗时换算。
    """
    lo = prior_slope(rel, dirs, rows, C_LO)
    hi = prior_slope(rel, dirs, rows, C_HI)
    steps_lo = target / hi if hi > 0 else float("inf")   # 上界斜率 ⇒ 最少步数
    steps_hi = target / lo if lo > 0 else float("inf")
    return {
        "rel": rel, "dirs": dirs, "rows": rows, "target": target,
        "slope_lo": lo, "slope_hi": hi,
        "steps_lo": steps_lo, "steps_hi": steps_hi,
        "forwards_lo": steps_lo * dirs * rows * 2,
        "forwards_hi": steps_hi * dirs * rows * 2,
    }


@dataclass
class Projection:
    """在线投影的结果。`verdict` ∈ ok / short / hopeless / stalled / unknown。"""
    verdict: str
    slope: float | None          # nats/步（最小二乘）
    projected: float | None      # 外推到 --steps 的 Δlogp（截到 target）
    target: float
    n: int                       # 用了几次读数
    reason: str = ""

    def line(self) -> str:
        if self.verdict == "unknown":
            return f"preflight: 读数不足（{self.n} 次），先不判"
        s = f"preflight: 斜率 {self.slope:+.4f} nats/步（{self.n} 次读数）⇒ 投影 Δlogp " \
            f"{self.projected:+.1f} / 门槛 {self.target:g}"
        return s + f"  [{self.verdict}] {self.reason}".rstrip()


def project(readings: list[tuple[int, float]], steps_total: int,
            target: float = FLIP_LO, min_points: int = 2) -> Projection:
    """读数 `[(step, Δlogp)]` → 最小二乘斜率 → 外推到 `steps_total` 并判 verdict。

    判据（阈值写死在这里，方便被测）：
      * `stalled`  最近两点斜率 ≤ 0 —— 已经在平台或跑偏，继续跑只是烧卡；
      * `hopeless` 投影 < 0.5·target —— 就算线性外推也差一倍，**这是白跑**；
      * `short`    0.5·target ≤ 投影 < target —— 方向对但步数不够，加步数或加 dirs/rows；
      * `ok`       投影 ≥ target。
    投影值截到 `target`（饱和后斜率必然掉，线性外推会吹大）。
    """
    pts = [(int(s), float(d)) for s, d in readings if d == d]
    if len(pts) < min_points:
        return Projection("unknown", None, None, target, len(pts), "至少要两次读数")
    n = len(pts)
    sx = sum(s for s, _ in pts)
    sy = sum(d for _, d in pts)
    sxx = sum(s * s for s, _ in pts)
    sxy = sum(s * d for s, d in pts)
    den = n * sxx - sx * sx
    if den <= 0:                      # 两次读数落在同一步：斜率无定义
        return Projection("unknown", None, None, target, n, "读数的步号重合")
    slope = (n * sxy - sx * sy) / den
    proj = min(slope * float(steps_total), target) if slope > 0 else slope * float(steps_total)
    last = sorted(pts)[-2:]
    tail = (last[1][1] - last[0][1]) / max(1, last[1][0] - last[0][0])
    if tail <= 0:
        return Projection("stalled", slope, proj, target, n,
                          f"最近两点斜率 {tail:+.4f} ≤ 0：平台或跑偏")
    if proj < 0.5 * target:
        return Projection("hopeless", slope, proj, target, n,
                          f"外推只有门槛的 {proj / target:.0%} ⇒ 白跑，改步长/dirs/rows 再来")
    if proj < target:
        return Projection("short", slope, proj, target, n,
                          f"外推到门槛的 {proj / target:.0%}：加步数或加 dirs/rows")
    return Projection("ok", slope, proj, target, n, "外推够到门槛（翻没翻仍要看生成判据）")
