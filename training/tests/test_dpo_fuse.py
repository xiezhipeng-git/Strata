"""`--dpo-fuse` 的数学等价性：一对序列合进一次前向 == 各跑一次。

这是 DPO 唯一的「每步少一趟权重流」手段（61 GiB/趟 ≈ 7 s），所以它必须先在**数值上**
被证明等价，再谈提速。这里用真 transformers 因果模型（2 层随机权重）对拍：
  * 两条序列长度不同（DPO 的 chosen/rejected 就是不同长），右侧 padding 不能污染结果；
  * 概率的切点仍是 `plen-1:`（与 `answer_logprobs` 同一个口径）。

37B 的手搓模块树是否支持 batch>1 不在这个测试的射程内 —— 那个只能在真权重上验，
`answer_logprobs_pair` 对形状做了显式校验（不支持就报错，不会静默给错数）。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_TRAINING = Path(__file__).resolve().parents[1]
for _d in ("", "backward"):
    _p = _TRAINING / _d
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    _HAS = True
except Exception:                                   # pragma: no cover
    _HAS = False


@unittest.skipUnless(_HAS, "需要 torch + transformers")
class FuseEquivalence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cfg = AutoConfig.for_model("qwen3", vocab_size=64, hidden_size=16, intermediate_size=32,
                                   num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                                   max_position_embeddings=64, tie_word_embeddings=False)
        cls.m = AutoModelForCausalLM.from_config(cfg).eval().float()
        cls.body, cls.head = cls.m.model, cls.m.lm_head

    def test_pair_matches_sequential(self):
        from sft import answer_logprobs, answer_logprobs_pair

        pairs = [([1, 5, 6, 7, 8, 9, 10], [1, 5, 11, 12]),      # chosen 长 / rejected 短
                 ([2, 13, 14], [2, 15, 16, 17, 18, 19]),        # chosen 短 / rejected 长
                 ([3, 20, 21, 22], [4, 23, 24, 25])]           # 等长
        for fc, fj in pairs:
            pc, pj = 2, 2
            with torch.no_grad():
                a = answer_logprobs(self.body, self.head, fc, pc)
                b = answer_logprobs(self.body, self.head, fj, pj)
                fa, fb = answer_logprobs_pair(self.body, self.head, (fc, fj), (pc, pj))
            self.assertEqual(a.shape, fa.shape)
            self.assertEqual(b.shape, fb.shape)
            self.assertLess(float((a - fa).abs().max()), 2e-5,
                            f"chosen 不一致：{(a - fa).abs().max()}")
            self.assertLess(float((b - fb).abs().max()), 2e-5,
                            f"rejected 不一致：{(b - fb).abs().max()}")

    def test_padding_does_not_leak_into_shorter_sequence(self):
        """短序列的结果不能因为它被 pad 到长序列的长度而改变。"""
        from sft import answer_logprobs, answer_logprobs_pair

        short = [7, 30, 31]
        lp_alone = answer_logprobs(self.body, self.head, short, 1)
        long = list(range(40, 40 + 20))
        with torch.no_grad():
            lp_pair, _ = answer_logprobs_pair(self.body, self.head, (short, long), (1, 1))
        self.assertLess(float((lp_alone.detach() - lp_pair).abs().max()), 2e-5)


if __name__ == "__main__":
    unittest.main()
