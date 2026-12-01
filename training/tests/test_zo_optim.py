"""零阶估计器的独立判据集：算法本身对不对，与训练器无关。

为什么单独钉（2026-11-14）：`_zo_step` 原先埋在一个 2000 行的训练器里，任何一个
「评测口径 / 模板 / 数据」问题都会让人怀疑到算法上，反过来也一样 —— 三个月里
每次都只能整体重跑才能判断「是算法错了还是尺子错了」。抽出 `training/zo/optim.py`
后，算法有 6 条可以离线秒过的判据：

  1. 线性损失 → pj 精确可算（估计量没有符号/系数错）
  2. 二次损失 → cos(ĝ, ∇L) == |cos(z, ∇L)|（零阶估计的方向性质，逐位级）
  3. rel == ‖实际位移‖ / ‖位移前的可动范数‖（步长读数的定义）
  4. step_max 可加：N 步总位移按 √N 增长并可规划
  5. momentum 跨步累积（vel 是状态，不是每步清零）
  6. 与旧 `EngineMezo._zo_step` 同 seed 同输入**逐位一致**（抽取没改数值）

第 6 条是回归锁：抽取重构只许搬家，不许改数。
"""

import argparse
import pathlib as _p
import sys as _s
import unittest

import numpy as np

for _d in (_p.Path(__file__).resolve().parent, _p.Path(__file__).resolve().parents[1],
           _p.Path(__file__).resolve().parents[1] / "mezo"):
    if str(_d) not in _s.path:
        _s.path.insert(0, str(_d))

from zo.optim import (Mezo, theta_norms, rel_cap_would_selflock,       # noqa: E402
                      theta_guard_exceeded, theta_ema_init, theta_ema_update,
                      direction_hint)


def make_theta(b_scale=0.0, rank=2, n_in=8, n_out=4):
    a = np.full((rank, n_in), 0.5, dtype=np.float32)
    b = np.full((n_out, rank), b_scale, dtype=np.float32)
    return {0: {"ssm_out": (a, b)}}


LAYOUT = {0: ("ssm_out", 8, 4)}


def vel_new_template(theta):
    """与 θ 同形状的零动量状态。"""
    return {l: {w: (np.zeros_like(a), np.zeros_like(b)) for w, (a, b) in theta[l].items()}
            for l in theta}


class LinearLoss:
    """L(θ) = slope·ΣB（对 B 线性）⇒ pj = slope·Σ(εz)/ε = slope·Σz，可精确断言。"""

    def __init__(self, slope=1.0):
        self.slope = slope
        self.calls = 0

    def __call__(self, th):
        self.calls += 1
        return self.slope * float(np.sum(th[0]["ssm_out"][1]))


class TestEstimatorMath(unittest.TestCase):
    def test_linear_pj_is_exact(self):
        """pj 必须等于 (L+ − L−)/2ε，没有漏系数 2、没有符号反。"""
        th = make_theta(0.0)
        opt = Mezo(LAYOUT, [0], eps=1e-3, dirs=1, momentum=0.0, facs=("b",))
        vel = opt.zeros(th)
        loss = LinearLoss(slope=1.0)
        rng = np.random.default_rng(11)
        z = opt.sample({0: dict(th[0])}, np.random.default_rng(11))   # 复现同一方向

        pj, _n, _r, _m, _mov = opt.step(th, vel, 0.0, loss, np.random.default_rng(11))
        want = float(np.sum(z[0]["ssm_out"][1]))
        self.assertAlmostEqual(pj[0], want, places=3, msg=f"pj {pj[0]} != Σz {want}")
        self.assertEqual(loss.calls, 2, "一步必须只调两次损失（±ε 各一次）")

    def test_quadratic_direction_identity(self):
        """二次损失 L = ½‖b − c‖² ⇒ ĝ ∝ (c−b) 方向；cos(ĝ,∇L) == |cos(z,∇L)|。

        这是零阶估计量的锐利判据（2026-10-29 test_zo 同一条）：它对每个方向逐个成立，
        不依赖平均、不依赖学习率，任何符号/缩放错误都会当场破掉。
        """
        c = np.arange(8, dtype=np.float32).reshape(4, 2) / 4.0
        grad_dir = lambda th: th[0]["ssm_out"][1] - c     # ∇L = b − c

        def L(th):
            d = th[0]["ssm_out"][1] - c
            return 0.5 * float(np.sum(d * d))

        for seed in (1, 2, 3):
            th = make_theta(0.0)
            opt = Mezo(LAYOUT, [0], eps=1e-3, dirs=1, momentum=0.0, facs=("b",))
            vel = opt.zeros(th)
            z = opt.sample({0: dict(th[0])}, np.random.default_rng(seed))
            pj, *_ = opt.step(th, vel, 0.0, L, np.random.default_rng(seed))
            g_hat = pj[0] * z[0]["ssm_out"][1]
            g_true = grad_dir(make_theta(0.0))
            cos = lambda u, v: float(np.sum(u * v) /
                                     (np.linalg.norm(u) * np.linalg.norm(v) + 1e-30))
            self.assertAlmostEqual(cos(g_hat, g_true), abs(cos(z[0]["ssm_out"][1], g_true)),
                                   places=5, msg=f"seed {seed}: cos 恒等式不成立")

    def test_zero_lr_does_not_move_theta(self):
        th = make_theta(0.01)
        b0 = th[0]["ssm_out"][1].copy()
        opt = Mezo(LAYOUT, [0], eps=1e-3, dirs=1, momentum=0.0, facs=("b",))
        opt.step(th, opt.zeros(th), 0.0, LinearLoss(), np.random.default_rng(0))
        np.testing.assert_array_equal(th[0]["ssm_out"][1], b0)


class TestScale(unittest.TestCase):
    def test_rel_identity(self):
        th = make_theta(0.01)
        b0 = th[0]["ssm_out"][1].copy()
        opt = Mezo(LAYOUT, [0], eps=1e-3, dirs=1, momentum=0.0, facs=("b",))
        _pj, _n, rel, _m, mov = opt.step(th, opt.zeros(th), 5e-5, LinearLoss(),
                                         np.random.default_rng(7))
        d = th[0]["ssm_out"][1].astype(np.float64) - b0.astype(np.float64)
        want = float(np.linalg.norm(d)) / float(np.linalg.norm(b0))
        self.assertLess(abs(rel - want) / want, 1e-5)
        self.assertAlmostEqual(mov, float(np.linalg.norm(th[0]["ssm_out"][1])), places=6)

    def test_nan_at_zero_b(self):
        th = make_theta(0.0)
        opt = Mezo(LAYOUT, [0], eps=1e-3, dirs=1, momentum=0.0, facs=("b",))
        _pj, _n, rel, _m, mov = opt.step(th, opt.zeros(th), 5e-5, LinearLoss(),
                                        np.random.default_rng(0))
        self.assertTrue(rel != rel, "起点可动范数为 0 ⇒ rel 无定义，必须是 NaN")
        self.assertGreater(mov, 0.0)

    def test_step_max_is_a_per_step_budget(self):
        """绝对上限是**每步**预算，总位移与预算成线性 ⇒ 可以规划。

        判据分三条：
          1. 任何一步的位移都不越界（严格）；
          2. N 步的总位移 ≤ N×预算（不越界），且明显小于无预算时的量级；
          3. 预算减半 ⇒ 总位移也大致减半。相对上限（--zo-rel）做不到第 3 条：
             它按当前范数的百分比放行，B 从 0 起时是**复利**，16.8→54→153→366 那个
             300 步曲线就是这么来的（2026-11-14 实测）。
        """
        def run(n, cap):
            th = make_theta(0.0)
            opt = Mezo(LAYOUT, [0], eps=1e-3, dirs=1, momentum=0.0,
                       facs=("b",), step_max=cap)
            vel = opt.zeros(th)
            rng = np.random.default_rng(5)
            worst = 0.0
            for _ in range(n):
                b0 = th[0]["ssm_out"][1].copy()
                opt.step(th, vel, 1.0, LinearLoss(), rng)      # lr 取 1，让上限说话
                worst = max(worst, float(np.linalg.norm(
                    th[0]["ssm_out"][1].astype(np.float64) - b0.astype(np.float64))))
            return worst, float(np.linalg.norm(th[0]["ssm_out"][1]))

        w, d_full = run(200, 1e-2)
        _w, d_half = run(200, 5e-3)
        self.assertLessEqual(w, 1e-2 * 1.000001, f"有单步越界：{w}")
        self.assertLessEqual(d_full, 1e-2 * 200)               # 不越界（平凡但必要）
        self.assertAlmostEqual(d_half / d_full, 0.5, delta=0.1,
                               msg=f"预算减半但总位移比 {d_half / d_full:.2f} —— 不可线性规划")

    def test_momentum_accumulates(self):
        """同方向两遍：无动量时第二步位移 == 第一步；有动量时第二步更大。"""
        def steps(mom):
            th = make_theta(0.0)
            opt = Mezo(LAYOUT, [0], eps=1e-3, dirs=1, momentum=mom, facs=("b",))
            vel = opt.zeros(th)
            out, prev = [], 0.0
            for i in range(2):
                opt.step(th, vel, 1e-2, LinearLoss(), np.random.default_rng(0))  # 同方向
                cur = float(np.linalg.norm(th[0]["ssm_out"][1]))
                out.append(cur - prev)
                prev = cur
            return out

        flat, mom = steps(0.0), steps(0.9)
        self.assertAlmostEqual(flat[0], flat[1], places=6, msg="无动量时两步必须一样")
        self.assertGreater(mom[1], mom[0] * 1.5, "动量没有累积")


class TestBitwiseParityWithOldImpl(unittest.TestCase):
    """抽取重构的回归锁：同一 seed、同一损失桩，新旧实现必须给出同样的 θ。"""

    def test_same_theta_same_pj(self):
        import mezo as legacy

        class Stub(legacy.EngineMezo):
            def __init__(self, dirs=3, momentum=0.9, zo_rel=0.0, step_max=0.0):
                self.args = argparse.Namespace(dirs=dirs, eps=1e-3, momentum=momentum,
                                               zo_factors="b", zo_rel=zo_rel,
                                               zo_step_max=step_max)
                self.layout = dict(LAYOUT)

            def loss_at(self, th, batch):
                return 1.0 * float(np.sum(th[0]["ssm_out"][1])) + 0.5 * float(
                    np.sum(th[0]["ssm_out"][1] ** 2))

        for kw in (dict(), dict(zo_rel=1e-3), dict(step_max=1e-2), dict(momentum=0.0)):
            old = Stub(**kw)
            th_old = make_theta(0.01)
            opt = Mezo(LAYOUT, [0], eps=1e-3, dirs=old.args.dirs,
                       momentum=old.args.momentum, facs=("b",),
                       rel_cap=kw.get("zo_rel", 0.0), step_max=kw.get("step_max", 0.0))
            th_new = make_theta(0.01)
            vel_old = dict(vel_new_template(th_old))
            vel_new = opt.zeros(th_new)
            for i in range(3):
                a = old._zo_step(th_old, vel_old, np.random.default_rng(100 + i),
                                 [], [0], 5e-5)
                b = opt.step(th_new, vel_new, 5e-5, lambda t: old.loss_at(t, []),
                             np.random.default_rng(100 + i))
                self.assertEqual(a[0], b[0], f"{kw} step {i}: pj 列不一致 {a[0]} vs {b[0]}")
                self.assertAlmostEqual(a[1], b[1], places=9)
                self.assertEqual(str(a[2]), str(b[2]), f"{kw} step {i}: rel 不一致")
                self.assertAlmostEqual(a[3], b[3], places=9)
                self.assertAlmostEqual(a[4], b[4], places=9)
            np.testing.assert_array_equal(th_old[0]["ssm_out"][1], th_new[0]["ssm_out"][1],
                                          err_msg=f"{kw}: 走完 3 步 θ 必须逐位相同")


class TestOnePoint(unittest.TestCase):
    """residual-feedback 单点估计：每步 1 次前向，默认关闭时行为逐位不变。"""

    def test_one_forward_per_step_after_the_first(self):
        th = make_theta(0.0)
        opt = Mezo(LAYOUT, [0], eps=1e-3, dirs=1, momentum=0.0, facs=("b",),
                   one_point=True)
        vel = opt.zeros(th)
        loss = LinearLoss(slope=1.0)
        rng = np.random.default_rng(7)
        for _ in range(3):
            opt.step(th, vel, 0.0, loss, rng)
        # 首步多一次中心基线，之后每步 1 次 ⇒ 4；两点估计是 6。
        self.assertEqual(loss.calls, 4, "单点估计除首步外每步只能调一次损失")

    def test_default_is_two_point(self):
        th = make_theta(0.0)
        opt = Mezo(LAYOUT, [0], eps=1e-3, dirs=1, momentum=0.0, facs=("b",))
        self.assertFalse(opt.one_point)
        loss = LinearLoss(slope=1.0)
        opt.step(th, opt.zeros(th), 0.0, loss, np.random.default_rng(7))
        self.assertEqual(loss.calls, 2, "默认必须仍是原文两点估计")

    def test_first_step_pj_matches_two_point_on_a_linear_loss(self):
        """线性损失下 `(L(θ+εz)−L(θ))/ε` 与 `(L+−L−)/2ε` 都等于 slope·Σz。"""
        rng_seed = 23
        z = Mezo(LAYOUT, [0], eps=1e-3, facs=("b",)).sample(
            make_theta(0.0), np.random.default_rng(rng_seed))
        want = float(np.sum(z[0]["ssm_out"][1]))
        for one in (False, True):
            th = make_theta(0.0)
            opt = Mezo(LAYOUT, [0], eps=1e-3, dirs=1, momentum=0.0, facs=("b",),
                       one_point=one)
            pj, *_ = opt.step(th, opt.zeros(th), 0.0, LinearLoss(1.0),
                              np.random.default_rng(rng_seed))
            self.assertAlmostEqual(pj[0], want, places=3,
                                   msg=f"one_point={one}: pj {pj[0]} != Σz {want}")


class TestStepMaxOverride(unittest.TestCase):
    """`step(..., step_max=)`：上限必须能被**每步**改写，否则 lr 曲线对它完全无效。

    为什么这是一条判据而不是「多一个参数」：裁剪作用在**施加的位移**上
    （`scale = cap / ‖lr·v‖`），cap 一旦钉死，位移范数就恒等于 cap、与 lr 无关
    ⇒ `--lr-schedule` 与 `--lr-final` 全部被重归一化吃掉，θ 以恒定速度随机游走。
    2026-11-21 实测（identity v4 冷启动，cap 0.03 / lr 1e-3 恒定 / 1500 步）：
    答案 CE 4.5748→0.8328 但 ‖θ‖ 2.82→6.95（2.46×），数学保持集 8/12→1/12
    （McNemar p=0.016，12 条全 `length` 自环），长锚 per-token logp 漂移
    −0.728 nats（同进程噪声底 std 0.0047 的 155×）。训练器据此每步把 cap 乘上
    lr 曲线的相对值 —— 这条通路必须有测试守着，否则「调了调度却没变化」无声无息。
    """

    def _delta(self, cap_override, lr=1.0, base_cap=1e-2):
        th = make_theta(0.0)
        b0 = th[0]["ssm_out"][1].copy()
        opt = Mezo(LAYOUT, [0], eps=1e-3, dirs=1, momentum=0.0,
                   facs=("b",), step_max=base_cap)
        opt.step(th, opt.zeros(th), lr, LinearLoss(), np.random.default_rng(3),
                 step_max=cap_override)
        d = th[0]["ssm_out"][1].astype(np.float64) - b0.astype(np.float64)
        return float(np.linalg.norm(d))

    def test_override_scales_the_step_linearly(self):
        full = self._delta(None)                 # 用实例上限
        quarter = self._delta(2.5e-3)            # 上限 × 0.25
        self.assertLessEqual(quarter, full * 1.000001)
        self.assertAlmostEqual(quarter / full, 0.25, delta=0.02,
                               msg=f"上限缩到 1/4 但位移比是 {quarter / full:.3f}")

    def test_override_overrides_not_min(self):
        """传更大的上限必须真的放大位移 —— 否则「覆盖」只是「取小」。"""
        bigger = self._delta(4e-2)
        self.assertAlmostEqual(bigger / self._delta(None), 4.0, delta=0.2)

    def test_clamped_flag_reports_the_binding(self):
        th = make_theta(0.0)
        opt = Mezo(LAYOUT, [0], eps=1e-3, dirs=1, momentum=0.0,
                   facs=("b",), step_max=1e-9)
        opt.step(th, opt.zeros(th), 1.0, LinearLoss(), np.random.default_rng(0))
        self.assertTrue(opt.clamped, "位移被上限钉死却没置位 ⇒ 训练器数不到这个症状")
        th2 = make_theta(0.0)
        opt2 = Mezo(LAYOUT, [0], eps=1e-3, dirs=1, momentum=0.0, facs=("b",))
        opt2.step(th2, opt2.zeros(th2), 1e-9, LinearLoss(), np.random.default_rng(0))
        self.assertFalse(opt2.clamped, "没给上限时不能自称被裁")


class TestRelCapSelflock(unittest.TestCase):
    """`rel_cap` 配 `facs=("b",)` 会自锁 —— 上限 ∝ 自己要长的那个量。

    2026-11-18 的回归：把 `--zo-rel` 默认值改成 1e-2 时没看默认 `--zo-factors` 是 `b`，
    于是「修步长」实际修成「每步只走首步的 rel 倍」，而 ‖B‖ 只能靠步长长大 ⇒ 参数几乎不动，
    **训练不报错、ΔCE 看着也在动**。这里钉两件事：判定函数认得这个组合；而且不是纸面推论
    —— 实跑能看到 ‖B‖ 被压住，换成 ab 就正常。
    """

    def test_predicate(self):
        self.assertTrue(rel_cap_would_selflock(("b",), 0.0))
        self.assertFalse(rel_cap_would_selflock(("b",), 1e-3), "resume 的 θ 非零时有分母，不算自锁")
        self.assertFalse(rel_cap_would_selflock(("a", "b"), 0.0), "A 是随机基，分母有常数基线")

    def _grow(self, facs, rel, steps=20):
        th = make_theta(0.0)
        opt = Mezo(LAYOUT, [0], eps=1e-3, dirs=1, momentum=0.0, facs=facs, rel_cap=rel)
        vel = opt.zeros(th)
        for i in range(steps):
            opt.step(th, vel, 1e-3, LinearLoss(), np.random.default_rng(100 + i))
        return float(np.linalg.norm(th[0]["ssm_out"][1]))

    def test_b_selflocks_and_ab_does_not(self):
        """自锁的指纹是「首步走满、之后每步只有 rel 倍」 ⇒ 20 步几乎不长。

        不是「完全不动」：第 1 步 mov_pre=0 不裁，‖B‖ 会到 s₁；此后每步 ≤ rel·‖B‖，
        20 步的上界就是 s₁·(1+19·rel)。所以判据是「相对 s₁ 只涨 rel×步数」，
        而自由跑是 √N 增长（随机方向），ab 则因分母恒为 ‖A‖ 而正常生长。
        """
        s1 = self._grow(("b",), 0.0, steps=1)
        free_b = self._grow(("b",), 0.0)
        cap_b = self._grow(("b",), 1e-2)
        cap_ab = self._grow(("a", "b"), 1e-2)
        self.assertLess(cap_b / s1, 1.5,
                        f"rel 1e-2 + facs b 的 20 步应几乎不长（≤1.5×s₁），实测 {cap_b / s1:.2f}×")
        self.assertGreater(free_b / s1, 2.0,
                           f"关掉上限时 20 步必须真的走（≈√20），实测 {free_b / s1:.2f}×")
        self.assertGreater(cap_ab, 3.0 * cap_b,
                           f"同样的 rel 换成 ab 有常数分母、不再自锁：ab {cap_ab:.3g} vs b {cap_b:.3g}")


class TestThetaGuard(unittest.TestCase):
    """`--theta-max-rel`：‖θ‖ 的**总量**上限（单步上限管不住累积）。

    为什么必须有这条：2026-11-22 identity v6 4000 步，`--zo-step-max 0.03` 被钉死 4000/4000 步，
    ‖θ‖ 2.82→5.85（2.07×）时生成进复读环、2.96× 时保持集 44/48→3/48，而 loss/ce 全程在降
    —— 训练侧没有任何读数会提前报警，只有 ‖θ‖ 涨幅可以。判据必须「给了非法值绝不误停」，
    否则一个 `--theta-max-rel 0` 的笔误会把训练停在第 0 步。
    """

    def test_triggers_only_above_limit(self):
        self.assertFalse(theta_guard_exceeded(5.0, 2.8, 2.0))
        self.assertFalse(theta_guard_exceeded(5.6, 2.8, 2.0))     # 恰好 2.0× 不算越界
        self.assertTrue(theta_guard_exceeded(5.61, 2.8, 2.0))
        self.assertTrue(theta_guard_exceeded(5.85, 2.82, 1.8))    # v6 的实际崩坏点

    def test_off_and_junk_never_stop(self):
        for rel in (0.0, -1.0, None, float("nan"), "off"):
            self.assertFalse(theta_guard_exceeded(99.0, 2.8, rel), f"rel={rel!r} 不该触发")
        # 起点范数为 0 / 读数 NaN：判不了，就不能停
        self.assertFalse(theta_guard_exceeded(99.0, 0.0, 2.0))
        self.assertFalse(theta_guard_exceeded(float("nan"), 2.8, 2.0))

    def test_guard_reads_the_same_norm_the_log_prints(self):
        """守护必须用日志里那一个 `|theta|`（a+b 全量），不能偷偷换成分量范数。"""
        theta = make_theta(b_scale=1.0)
        full, _moving = theta_norms(theta, list(LAYOUT), ("a", "b"))
        self.assertAlmostEqual(full, float(np.sqrt(2 * 8 * 0.25 + 4 * 2 * 1.0)), places=6)
        self.assertTrue(theta_guard_exceeded(full * 1.01, full, 1.001))
        self.assertFalse(theta_guard_exceeded(full, full, 1.001))


class TestDirectionHint(unittest.TestCase):
    """`direction_hint`：cos(prev) 均值落在噪声带 ⇒ 这次更新没在学，返回告警语。

    为什么必须有这条：2026-12-01 复盘 identity 全层（d=7,618,560、dirs 4、600 步）——
    `signal: cos(prev) −0.001` 一直打在同一行日志里，而 ‖θ‖ 涨到 1.76×、答案 CE 卡在
    0.86、生成进「…微调微调微调…」环，id20 峰 2/20。整段时期没有任何判据因为这条读数
    触发，改配方全靠事后评测（一次 2 h）。这条把「随机游走」变成当场可见的告警。
    """

    def test_fires_on_the_measured_random_walk(self):
        # 实测值：全层均匀方向连续诊断的 cos(prev) 在 ±0.01 内抖动
        msg = direction_hint([-0.001, 0.004, -0.000, 0.003, -0.006])
        self.assertIsNotNone(msg)
        self.assertIn("--zo-subspace", msg, "告警必须给出可执行的下一步，否则等于没说")

    def test_silent_on_a_real_signal(self):
        # 实测值：同数据同损失换 adaptive 子空间后 cos(prev) 0.82–0.99
        self.assertIsNone(direction_hint([0.902, 0.959, 0.934, 0.989, 0.842]))
        # lozo 子空间抖动大但仍在信号带外（0.05–0.53）—— 不该被噪声带吞掉
        self.assertIsNone(direction_hint([0.239, 0.273, 0.531, 0.389]))

    def test_needs_enough_samples(self):
        """首两步本来就该近正交：样本不足不判，否则每个 run 开头都误报一次。"""
        self.assertIsNone(direction_hint([-0.001, -0.002]))
        self.assertIsNone(direction_hint([]))
        self.assertIsNone(direction_hint(None))

    def test_junk_samples_are_dropped_not_counted(self):
        """None/NaN 不是「一个随机游走样本」，混进来会把均值拖向 0 造成假阳性。"""
        self.assertIsNone(direction_hint([0.9, None, float("nan"), "n/a"], min_n=1))
        self.assertIsNotNone(direction_hint([-0.001, None, 0.002, float("nan")], min_n=2))


class TestThetaEma(unittest.TestCase):
    """`--theta-avg`：把「漂移」和「随机游走」分开取。

    零阶每步位移的**模长**被 `--zo-step-max` 钉住，所以路径是定长的随机游走叠在一条漂移上：
    漂移贡献 logp 进展，随机游走只把 θ 推离 θ₀（解码器退化就发生在这条轴上）。EMA 对前者
    近似不动、对后者按 √窗口 压掉。判据不能只看「平均后 ‖θ‖ 变小了」——那连「什么都没学到」
    也满足；必须同时验「恒定漂移会原样保留」。
    """

    def test_init_is_a_deep_copy(self):
        theta = make_theta(b_scale=1.0)
        avg = theta_ema_init(theta, list(LAYOUT))
        avg[0]["ssm_out"][1][0, 0] = 99.0
        self.assertEqual(float(theta[0]["ssm_out"][1][0, 0]), 1.0)

    def test_one_update_moves_by_one_minus_beta(self):
        theta = make_theta(b_scale=0.0)
        avg = theta_ema_init(theta, list(LAYOUT))
        theta[0]["ssm_out"][1][:, :] = 1.0
        theta_ema_update(avg, theta, list(LAYOUT), 0.75)
        self.assertAlmostEqual(float(avg[0]["ssm_out"][1][0, 0]), 0.25, places=6)

    def test_constant_drift_is_kept(self):
        """θ 恒为 d ⇒ avg → d（窗口外无残留）：平均不能把「学到的东西」也一起抹掉。"""
        theta = make_theta(b_scale=0.0)
        avg = theta_ema_init(theta, list(LAYOUT))
        theta[0]["ssm_out"][1][:, :] = 2.0
        for _ in range(400):                      # β 0.99 ⇒ 400 步 ≫ 窗口 100
            theta_ema_update(avg, theta, list(LAYOUT), 0.99)
        self.assertAlmostEqual(float(avg[0]["ssm_out"][1][0, 0]), 2.0, delta=0.05)

    def test_noise_is_suppressed_drift_is_not(self):
        """本函数的全部理由：同样的 ‖位移‖，纯噪声被压、恒定漂移留下。

        起点要先落在稳态上：累积器是从**第一次看到的 θ** 起算的，所以从 0 起会带一段
        `β^T` 的滞后尾巴（200 步 0.99 还剩 13%），那是初始条件不是噪声；从噪声相位起算
        则会把那一次的噪声整段留在里面。两边都不是本函数要证明的事。
        """
        drift = 1.0
        noise = 1.0
        theta = make_theta(b_scale=0.0)
        theta[0]["ssm_out"][1][:, :] = drift              # 累积器从「干净的漂移」起算
        avg = theta_ema_init(theta, list(LAYOUT))
        for t in range(1, 200):
            sign = 1.0 if t % 2 == 0 else -1.0            # 零均值交替 ⇒ 期望位移 0
            theta[0]["ssm_out"][1][:, :] = drift + sign * noise
            theta_ema_update(avg, theta, list(LAYOUT), 0.99)
        got = float(avg[0]["ssm_out"][1][0, 0])
        self.assertAlmostEqual(got, drift, delta=0.05)     # 漂移在，只剩 (1−β)/(1+β) 的波纹
        self.assertGreater(abs(drift + noise - got), 0.5)  # 而 θ_T 还在 ±1 的噪声里

    def test_rejects_out_of_range_beta(self):
        theta = make_theta(b_scale=0.0)
        avg = theta_ema_init(theta, list(LAYOUT))
        for beta in (0.0, 1.0, 1.5, -0.1):
            with self.assertRaises(ValueError):
                theta_ema_update(avg, theta, list(LAYOUT), beta)


class TestSignalDiagnostics(unittest.TestCase):
    """零阶信号仪表：只读旁路，不许改数值、不许吃随机数。"""

    def test_diag_shape_and_cos_prev(self):
        th = make_theta(b_scale=1.0)
        vel = vel_new_template(th)
        opt = Mezo(LAYOUT, list(LAYOUT), eps=1e-3, dirs=1, momentum=0.9, facs=("b",))
        rng = np.random.default_rng(7)
        loss = LinearLoss()
        opt.step(th, vel, 1e-3, loss, rng)
        d0 = opt.diag
        self.assertEqual(d0["d"], 2 * 4)                 # rank×n_out，只训 B
        self.assertIsNone(d0["cos_prev"])                # 首步没有上一步 ĝ
        self.assertIsNone(d0["pj_snr"])                  # dirs=1 无信噪比
        self.assertAlmostEqual(d0["step_norm"], d0["scale"] * d0["step_pre"])
        self.assertIn("ssm_out", d0["g_by_hook"])
        self.assertIn("ssm_out", d0["step_by_hook"])
        opt.step(th, vel, 1e-3, loss, rng)
        d1 = opt.diag
        self.assertIsNotNone(d1["cos_prev"])
        self.assertGreaterEqual(d1["cos_prev"], -1.0)
        self.assertLessEqual(d1["cos_prev"], 1.0)

    def test_multi_dir_snr_and_ab_dim(self):
        th = make_theta(b_scale=1.0)
        opt = Mezo(LAYOUT, list(LAYOUT), eps=1e-3, dirs=4, momentum=0.0, facs=("a", "b"))
        opt.step(th, vel_new_template(th), 1e-4, LinearLoss(), np.random.default_rng(11))
        self.assertEqual(opt.diag["d"], 2 * 8 + 2 * 4)
        self.assertIsNotNone(opt.diag["pj_snr"])

    def test_reference_cos_recovers_a_real_gradient(self):
        """线性损失的真梯度恒定：参考投影必须明显为正（不是 cos(prev) 那种 0）。"""
        th = make_theta(b_scale=1.0)
        opt = Mezo(LAYOUT, list(LAYOUT), eps=1e-3, dirs=1, momentum=0.0, facs=("b",))
        opt.step(th, vel_new_template(th), 1e-3, LinearLoss(), np.random.default_rng(5))
        # 单方向估计与真梯度的夹角期望 ≈ E|Σz|/(‖z‖√d)，d=8 时约 0.3–0.5
        c = opt.reference_cos(th, LinearLoss(), np.random.default_rng(9), 512)
        self.assertIsNotNone(c)
        self.assertGreater(c, 0.15)

    def test_diag_does_not_touch_rng_or_theta(self):
        """同 seed 同损失，有无仪表跑出来的 θ 必须逐位相同。"""
        def run(with_diag):
            th = make_theta(b_scale=1.0)
            vel = vel_new_template(th)
            opt = Mezo(LAYOUT, list(LAYOUT), eps=1e-3, dirs=3, momentum=0.9, facs=("b",))
            rng = np.random.default_rng(23)
            for _ in range(4):
                out = opt.step(th, vel, 1e-3, LinearLoss(), rng)
            return th, out
        th_a, out_a = run(True)
        # 关闭旁路只需把 _fill_diag 变成空操作（数值路径完全相同）
        orig = Mezo._fill_diag
        try:
            Mezo._fill_diag = lambda self, *a, **k: None
            th_b, out_b = run(False)
        finally:
            Mezo._fill_diag = orig
        for l in th_a:
            for w in th_a[l]:
                np.testing.assert_array_equal(th_a[l][w][0], th_b[l][w][0])
                np.testing.assert_array_equal(th_a[l][w][1], th_b[l][w][1])
        np.testing.assert_array_equal(out_a[0], out_b[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)