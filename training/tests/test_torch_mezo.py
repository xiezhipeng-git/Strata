"""torch_mezo 的四条离线判据：layout 实测、θ 往返、换表生效、SCORE 口径。

不用真模型（0.8B 要 6 s 加载 + 显存），用两层 8 维的小网络把形状与口径钉住：
换表的 bug 一旦发生，表现为「训练跑完但 logp 不动」—— 那是最难从读数里看出来的形态，
所以这里直接用「随机化 B 后 score 必须变」来锁（与 mezo.py 的 adapter-check 同一条判据）。
"""

from __future__ import annotations

import pathlib
import sys
import types
import unittest

HERE = pathlib.Path(__file__).resolve().parent
for _d in (HERE.parent, HERE.parent / "backward", HERE.parent / "bench", HERE.parent / "mezo"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import numpy as np
import torch
from torch import nn

import lora as L
from torch_mezo import (TorchMezoEng, lora_layout, theta_from_model, torch_projs)


def tiny_model(n_layer: int = 2, dim: int = 8, vocab: int = 32, r: int = 2):
    """n_layer 层，每层 attn(q_proj/o_proj) + mlp(gate_proj) 三个 LoRA 投影 + lm_head。

    三个挂点是为了把 `--zo-projs` 的名字过滤也钉住（attn / ffn / out 各命中不同的子集）。
    """

    class Blk(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = L.LoRALinear(nn.Linear(dim, dim, bias=False), r=r, alpha=2 * r)
            self.o_proj = L.LoRALinear(nn.Linear(dim, dim, bias=False), r=r, alpha=2 * r)
            self.mlp = nn.Module()
            self.mlp.gate_proj = L.LoRALinear(nn.Linear(dim, dim, bias=False), r=r, alpha=2 * r)

        def forward(self, x):
            return self.q_proj(x) + self.o_proj(x) + self.mlp.gate_proj(x) - 2 * x

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(use_cache=True)   # TorchEng 会读它
            self.embed = nn.Embedding(vocab, dim)
            self.layers = nn.ModuleList([Blk() for _ in range(n_layer)])
            self.head = nn.Linear(dim, vocab, bias=False)

        def forward(self, input_ids, **kw):
            h = self.embed(input_ids)
            for b in self.layers:
                h = h + b(h)
            return types.SimpleNamespace(logits=self.head(h))

    torch.manual_seed(0)
    return M()


def fake_handle(model):
    return types.SimpleNamespace(model=model, describe=lambda: "tiny 0.01B", device=torch.device("cpu"))


class TestLayout(unittest.TestCase):
    def test_layout_shape_from_modules(self) -> None:
        m = tiny_model(n_layer=3, dim=8, r=2)
        lay = lora_layout(m)
        self.assertEqual(sorted(lay), [0, 1, 2])
        for l in lay:
            self.assertEqual(sorted(lay[l]), ["mlp.gate_proj", "o_proj", "q_proj"])
            for shape in lay[l].values():
                self.assertEqual(shape, (8, 8))

    def test_filter_keeps_and_drops_by_name(self) -> None:
        m = tiny_model()
        self.assertEqual(sorted(lora_layout(m, projs="attn")[0]), ["o_proj", "q_proj"])
        self.assertEqual(sorted(lora_layout(m, projs="ffn")[0]), ["mlp.gate_proj"])
        self.assertEqual(sorted(lora_layout(m, projs="out")[0]), ["o_proj"])
        with self.assertRaises(SystemExit):
            lora_layout(m, projs="nope")

    def test_projs_preset_mapping(self) -> None:
        # 引擎的 all+ffn 在 torch 侧就是「注入什么训什么」
        self.assertEqual(torch_projs("all+ffn"), "all")
        self.assertEqual(torch_projs("out"), "out")

    def test_no_lora_is_an_error(self) -> None:
        m = nn.Sequential(nn.Linear(4, 4))
        with self.assertRaises(SystemExit):
            lora_layout(m)


class TestThetaRoundTrip(unittest.TestCase):
    def test_read_back_matches_modules(self) -> None:
        m = tiny_model(n_layer=2, dim=8, r=2)
        lay = lora_layout(m)
        th = theta_from_model(m, lay)
        self.assertEqual(sorted(th), [0, 1])
        for l in th:
            a, b = th[l]["q_proj"]
            self.assertEqual(a.shape, (2, 8))
            self.assertEqual(b.shape, (8, 2))
            np.testing.assert_allclose(a, m.layers[l].q_proj.A.detach().numpy(), rtol=0, atol=0)
            np.testing.assert_allclose(b, 0.0)

    def test_missing_layer_is_an_error(self) -> None:
        m = tiny_model(n_layer=2)
        lay = lora_layout(m)
        lay[7] = {"q_proj": (8, 8)}      # 模型里没有第 7 层
        with self.assertRaises(SystemExit):
            theta_from_model(m, lay)


class TestSetTheta(unittest.TestCase):
    def test_write_changes_parameters(self) -> None:
        m = tiny_model(n_layer=2)
        lay = lora_layout(m)
        th = theta_from_model(m, lay)
        eng = TorchMezoEng(fake_handle(m), tok=None, log=lambda *_: None)
        th[1]["q_proj"] = (np.full((2, 8), 0.5, dtype=np.float32),
                           np.full((8, 2), 0.25, dtype=np.float32))
        eng.set_theta(th, lay)
        np.testing.assert_allclose(m.layers[1].q_proj.A.detach().numpy(), 0.5)
        np.testing.assert_allclose(m.layers[1].q_proj.B.detach().numpy(), 0.25)

    def test_shape_mismatch_is_refused(self) -> None:
        m = tiny_model(n_layer=1, r=2)
        lay = lora_layout(m)
        th = theta_from_model(m, lay)
        th[0]["q_proj"] = (np.zeros((4, 8), np.float32), np.zeros((8, 4), np.float32))  # rank 换成了 4
        eng = TorchMezoEng(fake_handle(m), tok=None, log=lambda *_: None)
        with self.assertRaises(SystemExit):
            eng.set_theta(th, lay)


class TestApplyNpz(unittest.TestCase):
    """`mezo.py --out` 的 npz（引擎命名）→ 模型参数。

    这条是评测的前置条件：npz 的键是 `a_<层>_<引擎挂点名>`，state_dict 要 `<模块名>.A`，
    两套名字没有公共前缀。配错不会报错、只会静默不动权重 —— 读数就变成「训练没效果」。
    所以测试钉两件事：值真的进去了；配不上的挂点在 strict 下必须报错。
    """

    def _npz(self, tmpdir, layers=(1,), projs=("q_proj",), rank=2):
        p = pathlib.Path(tmpdir) / "theta.npz"
        kw = {"layers": np.array(layers), "rank": rank, "alpha": 4.0}
        for l in layers:
            for w in projs:
                kw[f"a_{l}_{w}"] = np.full((rank, 8), 0.5, np.float32)
                kw[f"b_{l}_{w}"] = np.full((8, rank), 0.25, np.float32)
        np.savez(p, **kw)
        return str(p)

    def test_restores_only_the_listed_layers(self) -> None:
        from torch_mezo import apply_npz

        m = tiny_model(n_layer=2, dim=8, r=2)
        m.layers[0].q_proj.A.data.zero_()
        p = self._npz(self.enterContext(__import__("tempfile").TemporaryDirectory()))
        info = apply_npz(m, p)
        self.assertEqual(info["restored"], 1)
        self.assertEqual(info["layers"], [1])
        np.testing.assert_allclose(m.layers[1].q_proj.A.detach().numpy(), 0.5)
        np.testing.assert_allclose(m.layers[1].q_proj.B.detach().numpy(), 0.25)
        np.testing.assert_allclose(m.layers[0].q_proj.A.detach().numpy(), 0.0)   # 没动

    def test_unknown_projection_is_refused(self) -> None:
        from torch_mezo import apply_npz

        m = tiny_model(n_layer=1)
        tmp = self.enterContext(__import__("tempfile").TemporaryDirectory())
        # 全都不匹配：strict 与否都必须报错 —— 一个挂点都没恢复等于「这条臂没生效」，
        # 静默返回 0 会让评测把「基座」当成「训练后的模型」。
        p = self._npz(tmp, projs=("k_proj",))            # 模型里没有 k_proj
        with self.assertRaises(SystemExit):
            apply_npz(m, p)
        with self.assertRaises(SystemExit):
            apply_npz(m, p, strict=False)

    def test_partial_match_records_missing(self) -> None:
        from torch_mezo import apply_npz

        m = tiny_model(n_layer=1)
        tmp = self.enterContext(__import__("tempfile").TemporaryDirectory())
        p = self._npz(tmp, layers=(0,), projs=("q_proj", "k_proj"))   # q_proj 有、k_proj 没有
        info = apply_npz(m, p, strict=False)
        self.assertEqual(info["restored"], 1)
        self.assertEqual(info["missing"], [(0, "k_proj")])
        np.testing.assert_allclose(m.layers[0].q_proj.A.detach().numpy(), 0.5)

    def test_rank_mismatch_is_refused(self) -> None:
        from torch_mezo import apply_npz

        m = tiny_model(n_layer=1, r=2)
        p = self._npz(self.enterContext(__import__("tempfile").TemporaryDirectory()), rank=4)
        with self.assertRaises(SystemExit):
            apply_npz(m, p)


class TestScoreBatch(unittest.TestCase):
    """`score_batch` 必须与逐条 `score` 逐位同值（否则 `--batch-rows` 会悄悄换口径）。

    批生成那一课（2026-12-03）：批维会改 bf16 的累加顺序，长链上能漂 5 条判分。
    这里是**打分**不是解码，且右侧 padding 有 attention_mask 遮住，理论上逐位相同；
    用 fp32 小模型钉住 atol 2e-6，超了就是真有 bug（位置编码/掩码拼错）。
    """

    def test_batch_matches_single(self) -> None:
        m = tiny_model(n_layer=2, dim=8, vocab=32, r=2)
        eng = TorchMezoEng(fake_handle(m), tok=None, log=lambda *_: None)
        seqs = [[1, 2, 3], [4, 5], [6, 7, 8, 9, 10]]
        got = eng.score_batch(seqs)
        self.assertEqual(len(got), 3)
        for s, g in zip(seqs, got):
            one, _ = eng.score(s)
            self.assertEqual(g.shape, (len(s) - 1,))
            np.testing.assert_allclose(g, one, rtol=0, atol=2e-6)

    def test_short_and_empty_rows(self) -> None:
        eng = TorchMezoEng(fake_handle(tiny_model()), tok=None, log=lambda *_: None)
        out = eng.score_batch([[1], [2, 3]])
        self.assertEqual(out[0].size, 0)          # 1 token 无下一个位置
        self.assertEqual(out[1].size, 1)

    def test_empty_batch(self) -> None:
        eng = TorchMezoEng(fake_handle(tiny_model()), tok=None, log=lambda *_: None)
        self.assertEqual(eng.score_batch([]), [])


class TestScore(unittest.TestCase):
    def test_returns_n_minus_one_and_matches_manual(self) -> None:
        m = tiny_model(n_layer=2, vocab=32)
        lay = lora_layout(m)
        eng = TorchMezoEng(fake_handle(m), tok=None, log=lambda *_: None)
        ids = [1, 5, 9, 3]
        slp, _ms = eng.score(ids)
        self.assertEqual(len(slp), len(ids) - 1)
        with torch.no_grad():
            logits = m(torch.tensor([ids])).logits[0].float()
            lsm = torch.log_softmax(logits, dim=-1)
            want = [float(lsm[t, ids[t + 1]]) for t in range(len(ids) - 1)]
        np.testing.assert_allclose(slp, np.asarray(want, np.float32), rtol=1e-5, atol=1e-5)

    def test_swap_actually_changes_logp(self) -> None:
        """换表生效的判据：随机化 B 之后同一序列的 logp 必须变。

        这条如果失败，训练会「跑完但什么都没发生」—— mezo.py 的 adapter-check 是同一判据的
        引擎版；torch 后端它落在 set_theta 与 score 之间，所以这里单独钉一次。
        """
        m = tiny_model(n_layer=2)
        lay = lora_layout(m)
        th = theta_from_model(m, lay)
        eng = TorchMezoEng(fake_handle(m), tok=None, log=lambda *_: None)
        ids = [1, 4, 7, 2, 6]
        s0, _ = eng.score(ids)
        rng = np.random.default_rng(0)
        for l in th:
            a, b = th[l]["q_proj"]
            th[l]["q_proj"] = (a, rng.normal(0, 0.05, size=b.shape).astype(np.float32))
        eng.set_theta(th, lay)
        s1, _ = eng.score(ids)
        self.assertGreater(float(np.max(np.abs(s0 - s1))), 1e-5)

    def test_short_sequence_is_empty(self) -> None:
        m = tiny_model()
        eng = TorchMezoEng(fake_handle(m), tok=None, log=lambda *_: None)
        slp, ms = eng.score([3])
        self.assertEqual(len(slp), 0)
        self.assertEqual(ms, 0.0)


if __name__ == "__main__":
    unittest.main()
