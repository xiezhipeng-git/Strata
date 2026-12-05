"""torch 评测后端的契约测试（CPU，不连引擎、不需要真权重）。

钉住三件会**静默**错掉的事：
  1. `HFTok.encode` 必须 `add_special_tokens=False` —— 模板自己带 BOS，双 BOS 是另一个 prompt；
  2. EOS 不能进判分文本 —— 否则「答案段 = 答案 + <|endoftext|>」，子串判据还能过，
     但 clean/finish 的读数全歪；
  3. 换臂时 `zero()` 必须真的回到基座（B=0）—— 否则第二条臂评的是「上一条 + 这条」。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_TRAINING = Path(__file__).resolve().parents[1]
for _d in ("", "bench", "backward"):
    _p = _TRAINING / _d
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except Exception:                                   # pragma: no cover
    _HAS_TORCH = False


class HFTokContract(unittest.TestCase):
    def test_encode_does_not_add_special_tokens(self):
        from torcheng import HFTok

        calls = {}

        class FakeTok:
            eos_token_id = 7
            eos_token = "<eos>"

            def __call__(self, text, add_special_tokens=True, **kw):
                calls["add_special_tokens"] = add_special_tokens
                return {"input_ids": [1, 2, 3]}

            def decode(self, ids, skip_special_tokens=False):
                return f"<{len(list(ids))}>"

            def __len__(self):
                return 100

        tok = HFTok(FakeTok())
        self.assertEqual(tok.encode("<|im_start|>hi", parse_special=True), [1, 2, 3])
        self.assertIs(calls["add_special_tokens"], False)
        self.assertEqual(tok.decode([1, 2]), "<2>")
        self.assertEqual(tok.eos_token_id, 7)
        self.assertEqual(len(tok), 100)


@unittest.skipUnless(_HAS_TORCH, "需要 torch")
class TorchEngContract(unittest.TestCase):
    def _eng(self, gen_ids, eos=9, max_new=8):
        from torcheng import TorchEng

        class FakeModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.zeros(1))
                self.config = type("C", (), {"use_cache": False})()

            def generate(self, input_ids=None, max_new_tokens=0, **kw):
                return torch.tensor([list(input_ids[0].tolist()) + list(gen_ids)])

        class Tok:
            eos_token_id = eos
            eos_token = "<e>"

            def decode(self, ids, skip_special_tokens=False):
                return ",".join(map(str, ids))

        handle = type("H", (), {"model": FakeModel(), "describe": lambda self: "fake"})()
        return TorchEng(handle, Tok(), max_context=0, log=lambda *a, **k: None)

    def test_eos_is_stripped_and_finish_is_stop(self):
        eng = self._eng([11, 12, 9])
        new, ms = eng.gen([1, 2, 3], 8)
        self.assertEqual(new, [11, 12])
        self.assertEqual(eng.last_finish, "stop")
        self.assertGreaterEqual(ms, 0.0)

    def test_no_eos_means_length(self):
        eng = self._eng([11, 12, 13])
        new, _ = eng.gen([1], 8)
        self.assertEqual(new, [11, 12, 13])
        self.assertEqual(eng.last_finish, "length")

    def test_room_is_clamped_by_context(self):
        """预算再大也不能超过 `max_context - 题面 - 8`：越界在引擎侧是静默截断，
        torch 侧则是 `generate` 直接崩，两种都不该出现。"""
        eng = self._eng([11])
        seen = {}
        orig = eng.model.generate

        def spy(**kw):
            seen["max_new_tokens"] = kw["max_new_tokens"]
            return orig(**kw)

        eng.model.generate = spy
        eng.max_context = 10
        eng.gen([1, 2, 3], 4096)      # room = max(1, 10 - 3 - 8) = 1
        self.assertEqual(seen["max_new_tokens"], 1)

    def test_zero_returns_to_base(self):
        from torcheng import TorchEng

        class Inner(nn.Module):
            def __init__(self):
                super().__init__()
                self.A = nn.Parameter(torch.ones(2, 2))
                self.B = nn.Parameter(torch.ones(2, 2))

        class FakeModel(nn.Module):
            def __init__(self):
                super().__init__()
                # 真实 LoRALinear 的参数名是 `<模块路径>.A` / `.B`，所以这里必须嵌一层
                self.q_proj = Inner()
                self.config = type("C", (), {"use_cache": False})()

        tok = type("T", (), {"eos_token_id": 9, "eos_token": "<e>",
                             "decode": lambda self, ids, skip_special_tokens=False: ""})()
        handle = type("H", (), {"model": FakeModel(), "describe": lambda self: "fake"})()
        eng = TorchEng(handle, tok, log=lambda *a, **k: None)
        eng.zero()
        self.assertEqual(float(handle.model.q_proj.B.detach().abs().sum()), 0.0)
        self.assertEqual(float(handle.model.q_proj.A.detach().abs().sum()), 4.0)   # A 不动，只清 B


if __name__ == "__main__":
    unittest.main()
