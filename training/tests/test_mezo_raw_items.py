"""`--think-targets raw` 在「模板没有思考段」的通道上必须照样出数据（回归测试）。

2026-12-04 的 RSI 冒烟第一跑炸在这里：0.8B 的 think_off 模板不留思考段，
`if thinks and mode in ("both","on","raw")` 整条跳过，而 raw 又不在 ("both","off") 里
⇒ `load_items()` 静默返回空列表，随后 `batch_at` 里 `step % len(items)` 抛
ZeroDivisionError。现在 raw 独立成一条分支，并且空数据集在 run() 入口就报错。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from unittest import mock

_TRAIN = Path(__file__).resolve().parents[1]
# 逐个 insert(0)：**`training/mezo` 必须排在 `training` 前面**（最后插入 = 最靠前），
# 否则 `import mezo` 命中的是包目录 `training/mezo/__init__.py` 而不是 `mezo.py`。
for _d in (_TRAIN / "bench", _TRAIN / "backward", _TRAIN, _TRAIN / "mezo"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import mezo  # noqa: E402

EOS = 999


class FakeTok:
    """每个字符一个 id；`parse_special=True` 时 `<|im_end|>` 整体是一个 id。"""

    def __init__(self):
        self.special_ids = {"tokenizer.ggml.eos_token_id": EOS}

    def encode(self, s, parse_special=True):
        if parse_special and "<|im_end|>" in s:
            head, _, tail = s.partition("<|im_end|>")
            return [ord(c) for c in head] + [EOS] + [ord(c) for c in tail]
        return [ord(c) for c in s]


def _inst(think_mode: str):
    inst = mezo.SftMezo.__new__(mezo.SftMezo)
    inst.args = argparse.Namespace(data="jsonl:x", word="W", think_preface="generic",
                                   system_prompt="", reasoning_effort="", pack="p",
                                   conv_data="")
    inst.tok = FakeTok()
    inst.render = lambda q: f"P:{q}"
    inst.eos = EOS
    inst.think_mode = think_mode
    return inst


def _items(think_mode: str, thinks: bool, rows=(("q1", "a1"), ("q2", "a2"))):
    inst = _inst(think_mode)
    with mock.patch.object(mezo, "load_data", lambda *a, **k: list(rows)), \
            mock.patch.object(mezo, "template_thinks", lambda r: thinks), \
            mock.patch.object(mezo, "load_template",
                              lambda *a, **k: (lambda q: f"OFF:{q}")):
        return inst.load_items()


def test_raw_yields_items_when_template_has_no_think_segment():
    items = _items("raw", thinks=False)
    assert len(items) == 2                                   # 回归：曾经是 0
    seq, start = items[0]["seq"], items[0]["start"]
    assert seq[start:] == [ord(c) for c in "a1"] + [EOS]     # 目标原样 + 末尾 eos


def test_raw_does_not_add_a_synthetic_preface():
    items = _items("raw", thinks=True)
    seq, start = items[0]["seq"], items[0]["start"]
    assert seq[start:] == [ord(c) for c in "a1"] + [EOS]     # thinks=True 也不补前言


def test_off_still_uses_the_off_renderer():
    items = _items("off", thinks=True)
    assert len(items) == 2


def test_on_without_think_segment_still_raises():
    import pytest
    with pytest.raises(SystemExit):
        _items("on", thinks=False)
