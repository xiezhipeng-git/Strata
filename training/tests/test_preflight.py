"""预检（`mezo/preflight.py`）的纯逻辑测试 —— 不碰 torch、不碰引擎。"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

_TRAIN = Path(__file__).resolve().parents[1]
if str(_TRAIN / "mezo") not in sys.path:
    sys.path.insert(0, str(_TRAIN / "mezo"))

import preflight as pf  # noqa: E402


def test_rel_step_is_cap_over_theta0():
    assert pf.rel_step(0.03, 2.82) == pytest.approx(0.03 / 2.82)
    # 同一个 cap 在全 48 层（‖θ₀‖ 13.86）上只有末 2 层（2.82）的 1/4.9
    assert pf.rel_step(0.03, 13.86) / pf.rel_step(0.03, 2.82) == pytest.approx(2.82 / 13.86)


def test_rel_step_rejects_zero_norm():
    with pytest.raises(ValueError):
        pf.rel_step(0.03, 0.0)


def test_prior_slope_matches_measured_c():
    # 0.8B small_mezo_v4：rel 6.7e-3 → 0.0030 nats/步（c≈0.45）
    assert pf.prior_slope(6.7e-3, 1, 1, pf.C_LO) == pytest.approx(0.0030, rel=0.05)
    # 35B head_v4：rel 1.06e-2 → 0.0097（c≈0.92，取上界）
    assert pf.prior_slope(1.06e-2, 1, 1, pf.C_HI) == pytest.approx(0.0097, rel=0.08)


def test_prior_slope_scales_sqrt_dirs_rows():
    # dirs 1→4 实测斜率 ×1.85 ≈ √4
    base = pf.prior_slope(6.7e-3, 1, 1)
    assert pf.prior_slope(6.7e-3, 4, 1) / base == pytest.approx(2.0, rel=1e-6)
    assert pf.prior_slope(6.7e-3, 2, 21) / base == pytest.approx(math.sqrt(42))


def test_prior_reports_step_and_forward_range():
    p = pf.prior(1.06e-2, dirs=1, rows=1, target=38.0)
    assert p["steps_lo"] < p["steps_hi"]                  # 上界斜率 ⇒ 更少步数
    assert p["forwards_hi"] == pytest.approx(p["steps_hi"] * 2)
    # 35B head_v4 实测 4000 步到 +38.65，先验下界给的步数应当同量级（不要求精确）
    assert 2000 < p["steps_hi"] < 12000


def test_project_unknown_with_one_reading():
    r = pf.project([(10, 1.0)], 4000)
    assert r.verdict == "unknown" and r.slope is None


def test_project_unknown_on_duplicate_steps():
    r = pf.project([(10, 1.0), (10, 2.0)], 4000)
    assert r.verdict == "unknown"


def test_project_ok_and_caps_at_target():
    # 斜率 0.01 nats/步 × 4000 步 = 40 ≥ 38 ⇒ ok，且投影截到门槛（饱和后不许吹大）
    r = pf.project([(100, 1.0), (200, 2.0), (300, 3.0)], 4000, target=38.0)
    assert r.verdict == "ok"
    assert r.projected == pytest.approx(38.0)


def test_project_short():
    # 斜率 0.005 × 4000 = 20 → 门槛 30 的 67% ⇒ short
    r = pf.project([(100, 0.5), (200, 1.0)], 4000, target=30.0)
    assert r.verdict == "short"
    assert 0.5 * 30.0 <= r.projected < 30.0


def test_project_hopeless_is_the_white_run_case():
    # fl35_out 的形状：4000 步只 +11.1 ⇒ 外推远低于门槛的一半
    r = pf.project([(1000, 2.8), (4000, 11.1)], 4000, target=38.0)
    assert r.verdict == "hopeless"
    assert r.projected < 0.5 * 38.0


def test_project_stalled_when_last_two_flat_or_falling():
    r = pf.project([(100, 5.0), (200, 9.0), (300, 8.5)], 4000, target=30.0)
    assert r.verdict == "stalled"


def test_project_uses_least_squares_not_endpoint_diff():
    # 端点差会给出 0.02，LSQ 给出 0.01（三点共线之外的扰动）
    r = pf.project([(100, 1.0), (200, 5.0), (300, 3.0)], 1000, target=30.0)
    assert r.slope == pytest.approx(0.01, abs=1e-9)


def test_projection_line_mentions_verdict():
    r = pf.project([(100, 1.0), (200, 2.0)], 4000, target=30.0)
    assert "preflight" in r.line() and r.verdict in r.line()
