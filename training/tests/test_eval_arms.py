"""多臂评测的「同一份文件」事故（2026-12-04）—— 两条不变量各一条单测。

事故长这样：三条臂的产物都叫 `runs/<tag>/adapter.pt`（`sft.py` / `mezo.py` 的固定输出名），
`load_arm` 里按 **源文件名** 造中间 gguf ⇒ 三次转换写同一个 `work/adapter.gguf`，后写的覆盖
先写的；`--arms` 里三条臂的 `gguf` 于是全指向最后一条的权重。评测照常跑完、日志照常打
`[+N/-0]`，读数却是「三条臂一模一样」—— 当时实测同一条臂独评 14/20、三臂一起评 0/20。

所以不变量有两条，缺一条就会静默错表：
  1. **中间产物按臂名命名**：不同臂 ⇒ 不同路径（哪怕源文件同名）；
  2. **同组内路径必须互不相同**：撞了就在起引擎之前报错，不产出看起来正常的数。
"""

from __future__ import annotations

import pathlib as _p
import sys as _s

import pytest

_ROOT = _p.Path(__file__).resolve().parents[1]
for _d in (_ROOT, _ROOT / "common", _ROOT / "bench", _ROOT / "mezo", _ROOT / "backward"):
    if str(_d) not in _s.path:
        _s.path.insert(0, str(_d))

import eval_unified as EU  # noqa: E402


def test_artifact_path_uses_arm_name_not_source_stem(tmp_path):
    """三条臂的源文件都叫 adapter.pt，中间产物必须三个路径。"""
    srcs = [tmp_path / tag / "adapter.pt" for tag in ("sft_short", "sft_long", "sft_long300")]
    names = ["sft_short", "sft_long", "sft_long300"]
    paths = [EU._arm_artifact(tmp_path / "work", n, ".pt") for n in names]
    assert len({str(p) for p in paths}) == 3, f"中间产物撞名：{paths}"
    assert all(p.name != srcs[0].name for p in paths), "还在按源文件名命名"
    assert len({str(s) for s in srcs}) == 3          # 源文件本身不撞，是 stem 撞


def test_artifact_path_sanitizes_name(tmp_path):
    p = EU._arm_artifact(tmp_path, "a/b:c", ".pt")
    assert p.parent == tmp_path and p.suffix == ".gguf"
    assert "/" not in p.name and ":" not in p.name


def test_distinct_arms_rejects_shared_file():
    arms = [{"name": "a", "src": "x/adapter.pt", "gguf": "w/a.gguf"},
            {"name": "b", "src": "y/adapter.pt", "gguf": "w/a.gguf"}]
    with pytest.raises(SystemExit):
        EU._assert_distinct_arms(arms)


def test_distinct_arms_rejects_duplicate_name():
    arms = [{"name": "a", "src": "x/adapter.pt", "gguf": "w/a.gguf"},
            {"name": "a", "src": "y/adapter.pt", "gguf": "w/b.gguf"}]
    with pytest.raises(SystemExit):
        EU._assert_distinct_arms(arms)


def test_distinct_arms_accepts_normal_case():
    arms = [{"name": "a", "src": "x/adapter.pt", "gguf": "w/a.gguf"},
            {"name": "b", "src": "y/adapter.pt", "gguf": "w/b.gguf"}]
    EU._assert_distinct_arms(arms)          # 不抛
