"""LoRA 可训范围的单一出处 —— 锁「训练侧三份清单都从 common.lora.ENGINE_HOOKS 派生」。

背景（2026-11-26）：哪些权重能挂 LoRA 由引擎的 LoRA 模块决定（lora_adapters.cpp 的三张表，
不在表里的张量拒载）。训练侧却抄了三份互不一致的清单：MeZO 挂点表（10，对）、反传导出 MAP
（7，缺 3 个共享专家）、反传 --targets 默认（12，多 2 个引擎不认的 in_proj_a/b）。结果所有
历史 run 只训过输出投影 —— MeZO 还是末 2 层。这里守住：
  * 三份清单彼此一致（都从 ENGINE_HOOKS 来）；
  * 预设的模块数 / d 与真机几何下的实测量相符（48 / 156 / 144 / 300）；
  * 反传导出不再丢共享专家 LoRA，仍丢引擎不适配的模块并记在 skipped 里；
  * 默认值里没有叶子名（`q_proj` 会误挂 indexer）。
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _d in (HERE, ROOT, os.path.join(ROOT, "backward"), os.path.join(ROOT, "mezo"), os.path.join(ROOT, "bench")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np  # noqa: E402

from common import lora as clora  # noqa: E402

# 真机几何（Swift-Qwen3.8-Flash-Next，read_geometry 量出；2026-11-26）：48 层，N=2560，QSA 每 4 层。
GDN = {"attn_qkv": (2560, 10240), "attn_gate": (2560, 6144), "ssm_out": (6144, 2560)}
QSA = {"attn_q": (2560, 12288), "attn_k": (2560, 512), "attn_v": (2560, 512), "attn_output": (6144, 2560)}
SHX = {"ffn_gate_shexp": (2560, 640), "ffn_up_shexp": (2560, 640), "ffn_down_shexp": (640, 2560)}
REAL = {"block_count": 48, "embedding_length": 2560, "attention.head_count": 16, "attention.key_length": 384,
        "full_attention_interval": 4, "ssm.inner_size": 6144,
        "layer_dims": {l: {**(QSA if l % 4 == 3 else GDN), **SHX} for l in range(48)}}
# 合成几何（无 layer_dims）：只支持 "out"，与历史公式逐字相同
SYN = {"block_count": 8, "embedding_length": 32, "attention.head_count": 4,
       "attention.key_length": 8, "full_attention_interval": 4, "ssm.inner_size": 24}


class TestSingleSource(unittest.TestCase):
    def test_engine_hooks_shape(self):
        hooks = [h for fam in clora.ENGINE_HOOKS.values() for h in fam]
        hfs = [hf for fam in clora.ENGINE_HOOKS.values() for hf in fam.values()]
        self.assertEqual(len(hooks), 10, "引擎适配 10 个投影：注意力 7 + 共享专家 3")
        self.assertEqual(len(set(hooks)), 10)
        self.assertEqual(len(set(hfs)), 10, "HF 后缀两两不同（MAP 靠它反查）")
        self.assertEqual(clora.ATTN_HOOKS, ("attn_q", "attn_k", "attn_v", "attn_output",
                                            "attn_qkv", "attn_gate", "ssm_out"))
        self.assertEqual(clora.FFN_HOOKS, ("ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"))
        self.assertEqual(clora.HOOKS_APPLIED_EVERYWHERE, clora.ATTN_HOOKS + clora.FFN_HOOKS)
        self.assertEqual(clora.HOOKS_LOADER_ONLY, ())    # 2026-11-27 引擎补齐 lm_run/q36 后清空
        for hf in hfs:
            self.assertIn(".", hf, "必须写成点号后缀：叶子名会误挂 indexer / 分不清路由专家")

    def test_inverse_maps_are_inverse(self):
        self.assertEqual({v: k for k, v in clora.HOOK_TO_HF.items()}, clora.HF_TO_HOOK)
        self.assertEqual(len(clora.ENGINE_TARGETS), 10)
        self.assertEqual(set(clora.ENGINE_TARGETS), set(clora.HOOK_TO_HF.values()))

    def test_backward_export_map_is_derived(self):
        import lora_to_gguf

        self.assertEqual(lora_to_gguf.MAP, clora.HF_TO_HOOK, "导出 MAP 必须是 ENGINE_HOOKS 的反查")
        self.assertEqual(lora_to_gguf.MAP["shared_expert.down_proj"], "ffn_down_shexp",
                         "2026-11-26 之前 MAP 缺共享专家三件：反传训了的 FFN 导出时被丢")

    def test_backward_default_targets_are_derived(self):
        import lora

        self.assertEqual(lora.DEFAULT_TARGETS, clora.ENGINE_TARGETS)
        self.assertEqual(set(lora.DEFAULT_TARGETS) & set(lora.HF_ONLY_TARGETS), set(),
                         "引擎不适配的 in_proj_a/b 不许进默认值")
        self.assertEqual(lora.HF_ONLY_TARGETS, ("linear_attn.in_proj_a", "linear_attn.in_proj_b"))
        import unilora  # noqa: F401  （它 re-export DEFAULT_TARGETS，sft/grpo 接口要一致）
        self.assertEqual(unilora.DEFAULT_TARGETS, lora.DEFAULT_TARGETS)


class TestPresets(unittest.TestCase):
    def test_module_counts_on_real_geometry(self):
        got = {p: sum(len(v) for v in clora.adapter_layout(REAL, p).values())
               for p in ("out", "all", "ffn", "all+ffn")}
        self.assertEqual(got, {"out": 48, "all": 156, "ffn": 144, "all+ffn": 300})

    def test_each_layer_gets_only_its_family_plus_shexp(self):
        lay = clora.adapter_layout(REAL, "all+ffn")
        self.assertEqual(set(lay[0]), set(GDN) | set(SHX), "GDN 层不得出现 attn_q/k/v/output")
        self.assertEqual(set(lay[3]), set(QSA) | set(SHX), "QSA 层不得出现 attn_qkv/attn_gate/ssm_out")
        out = clora.adapter_layout(REAL, "out")
        self.assertEqual(list(out[0]), ["ssm_out"])
        self.assertEqual(list(out[3]), ["attn_output"])

    def test_d_matches_measured(self):
        """rank 4：out / all / ffn / all+ffn 的 d（只训 B / A+B），与 2026-11-26 真机 read_geometry 的量相同。"""
        want = {"out": (491_520, 1_671_168), "all": (3_489_792, 5_775_360),
                "ffn": (737_280, 1_843_200), "all+ffn": (4_227_072, 7_618_560)}
        for p, (d_b, d_ab) in want.items():
            lay = clora.adapter_layout(REAL, p)
            self.assertEqual(clora.scope_stats(lay, 4, "b")["d"], d_b, p)
            self.assertEqual(clora.scope_stats(lay, 4, "ab")["d"], d_ab, p)

    def test_history_mezo_arm_scope(self):
        """历史 MeZO 臂 = 末 2 层 + out + rank 4（A+B）⇒ d = 69,632。把这个数钉住：
        新默认（全 48 层 + all）是它的 83 倍，每步 d 必须另想办法（--zo-factors b / --zo-block）。"""
        import guard

        lay = clora.adapter_layout(REAL, "out")
        keep, desc = guard.pick_layers(sorted(lay), 2, "")
        self.assertEqual(keep, [46, 47])
        self.assertIn("末 2 层", desc)
        sub = {l: lay[l] for l in keep}
        self.assertEqual(clora.scope_stats(sub, 4, "ab")["d"], 69_632)
        full = clora.adapter_layout(REAL, "all")
        self.assertEqual(clora.scope_stats(full, 4, "ab")["d"], 5_775_360)

    def test_synthetic_out_unchanged(self):
        """合成 GEOM 的 out 布局与历史公式逐字相同（其他测试都吃它）。"""
        lay = clora.adapter_layout(SYN)
        for l in range(8):
            qsa = l % 4 == 3
            self.assertEqual(list(lay[l]), ["attn_output" if qsa else "ssm_out"])
            self.assertEqual(lay[l][list(lay[l])[0]], (32 if qsa else 24, 32))
        with self.assertRaises(SystemExit):
            clora.adapter_layout(SYN, "all")

    def test_bad_preset(self):
        with self.assertRaises(SystemExit):
            clora.adapter_layout(REAL, "everything")


class TestScopeStats(unittest.TestCase):
    def test_line_reports_scope_without_stale_warning(self):
        # 2026-11-27 引擎补齐 lm_run/q36 后不再有 loader-only 告警。
        self.assertNotIn("lm_run", clora.scope_line(clora.adapter_layout(REAL, "all"), 4, "b"))
        self.assertNotIn("不 apply", clora.scope_line(clora.adapter_layout(REAL, "ffn"), 4, "b"))
        line = clora.scope_line(clora.adapter_layout(REAL, "all+ffn"), 4, "ab")
        self.assertIn("300 个模块", line)
        self.assertIn("A+B", line)
        self.assertNotIn("ffn_down_shexp", clora.scope_stats(clora.adapter_layout(REAL, "all"), 4)["loader_only"])

    def test_parse_only(self):
        import lora_scope

        msg = ("LORA failed: ERR D:\\x\\p.gguf: blk.0.zzz_probe.weight: the engine adapts only "
               "attn_qkv, attn_gate, ssm_out, ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp on this layer")
        self.assertEqual(lora_scope._parse_only(msg),
                         ["attn_qkv", "attn_gate", "ssm_out", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"])
        self.assertIsNone(lora_scope._parse_only("LORA failed: ERR something else"))


class TestBackwardExport(unittest.TestCase):
    """反传 state_dict → 引擎 GGUF：10 个挂点一个不丢，引擎不适配的仍丢并记账。"""

    def setUp(self):
        try:
            import torch  # noqa: F401
        except ImportError:      # pragma: no cover
            self.skipTest("torch 不可用")
        import lora_to_gguf
        self.m = lora_to_gguf
        self.tmp = tempfile.mkdtemp()

    def _sd(self, mod: str, n_in: int, n_out: int, r: int = 2):
        import torch

        return {f"model.layers.{mod}.A": torch.randn(r, n_in), f"model.layers.{mod}.B": torch.randn(n_out, r)}

    def test_all_ten_export_and_engine_unadapted_are_skipped(self):
        from gguf_reader import GGUFFile

        sd = {}
        for hf in clora.HOOK_TO_HF.values():
            # GDN 挂点与共享专家挂在第 0 层（GDN），QSA 的 q/k/v/o 挂在第 3 层（QSA）
            l = 3 if hf.startswith("self_attn") else 0
            sd.update(self._sd(f"{l}.{hf}", *REAL["layer_dims"][l][clora.HF_TO_HOOK[hf]]))
        sd.update(self._sd("0.linear_attn.in_proj_a", 2560, 32))          # 引擎不适配
        sd.update(self._sd("3.self_attn.indexer.q_proj", 2560, 128))      # 引擎不适配（叶子名 q_proj 的坑）
        sd.update(self._sd("0.mlp.experts.0.gate_proj", 2560, 640))       # 路由专家：引擎不适配
        path = os.path.join(self.tmp, "x.gguf")
        r = self.m.write_adapter(sd, path, alpha=32.0)
        names = sorted(t.name for t in GGUFFile(path).tensors)
        want = sorted(f"blk.{l}.{h}.weight.{ab}"
                      for l, fam in ((0, GDN), (0, SHX), (3, QSA))     # 共享专家这次只挂在第 0 层
                      for h in fam for ab in ("lora_a", "lora_b"))
        self.assertEqual(names, want)
        self.assertEqual(r["layers"], len(GDN) + len(SHX) + len(QSA),
                         "write_adapter 返回的 layers 是写出的模块数：10 个挂点一个不丢")
        sk = " ".join(r["skipped"])
        self.assertIn("in_proj_a", sk)
        self.assertIn("indexer.q_proj", sk)
        self.assertIn("experts.0.gate_proj", sk)
        self.assertEqual(len(r["skipped"]), 3)

    def test_shared_expert_suffix_does_not_catch_routed_expert(self):
        sd = self._sd("0.mlp.shared_expert.gate_proj", 2560, 640)
        sd.update(self._sd("0.mlp.experts.7.up_proj", 2560, 640))
        r = self.m.write_adapter(sd, os.path.join(self.tmp, "y.gguf"), alpha=32.0)
        self.assertEqual(r["layers"], 1)
        self.assertEqual(len(r["skipped"]), 1)
        self.assertIn("experts.7.up_proj", r["skipped"][0])


if __name__ == "__main__":
    unittest.main()
