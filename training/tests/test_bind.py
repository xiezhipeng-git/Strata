"""bind：训练器与模型家族之间那张契约。

为什么要钉住（2026-12-02）：这层是为了让"再加一个模型"只加一个 backend、不改训练器。
最容易坏的不是加载，而是**顺序**与**静默降级**：

  1. `freeze()` 必须在 `inject()` 之前。反过来的话 `freeze_all` 会把刚挂上的 A/B 一起冻掉，
     训练照跑、loss 照降（其实什么都没学）—— 日志上看不出来；
  2. `hf` 后端没有引擎 adapter。硬写一份 arch 不对的 GGUF，引擎会在换表那一刻拒载，
     而训练已经白跑 —— 所以必须在这里主动停；
  3. `auto` 挂载点的默认值按家族不同。hf 后端如果沿用引擎那 10 个投影，稠密模型只匹配到
     q/k/v/o 四个（`shared_expert.*` / `linear_attn.*` 一个都没有），MLP 全程不训。

这些都用 CPU 上的假模型钉住，不需要权重、不需要 GPU。
"""

# --- path bootstrap: this file sits under training/tests/; shared modules are one level up ---
import pathlib as _p, sys as _s
for _d in (_p.Path(__file__).resolve().parent,
           _p.Path(__file__).resolve().parents[1],
           _p.Path(__file__).resolve().parents[1] / "backward",
           _p.Path(__file__).resolve().parents[1] / "mezo"):
    if str(_d) not in _s.path:
        _s.path.insert(0, str(_d))

import json
import os
import tempfile
import unittest

import torch
import torch.nn as nn

import bind
from common.lora import ENGINE_TARGETS


class _Blk(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(d, d, bias=False)
        self.self_attn.k_proj = nn.Linear(d, d, bias=False)
        self.self_attn.v_proj = nn.Linear(d, d, bias=False)
        self.self_attn.o_proj = nn.Linear(d, d, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(d, 2 * d, bias=False)
        self.mlp.up_proj = nn.Linear(d, 2 * d, bias=False)
        self.mlp.down_proj = nn.Linear(2 * d, d, bias=False)


class _Body(nn.Module):
    def __init__(self, d: int, n: int = 2):
        super().__init__()
        self.layers = nn.ModuleList([_Blk(d) for _ in range(n)])


class _FakeLM(nn.Module):
    """最普通的 HF 形状：model.layers.* + lm_head。"""

    def __init__(self, d: int = 8, vocab: int = 32, n: int = 2):
        super().__init__()
        self.model = _Body(d, n)
        self.lm_head = nn.Linear(d, vocab, bias=False)


class _Wrapped(nn.Module):
    """多模态外壳：body 在 model.language_model 里（Qwen3.5-MoE 就是这形状）。"""

    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = _Body(8, 1)
        self.lm_head = nn.Linear(8, 32, bias=False)


def _hf_handle(model: nn.Module | None = None) -> bind.ModelHandle:
    return bind.ModelHandle("hf", model or _FakeLM(), source="<fake>")


class DetectKind(unittest.TestCase):
    def test_gguf_wins(self):
        self.assertEqual(bind.detect_kind(gguf=["a.gguf"], model_dir=""), "qwen4exp")

    def test_gguf_arch_is_read_from_the_header(self):
        """合成一个只有 metadata 的 GGUF：arch 认错会让 adapter 被引擎拒载，也会让
        qwen35moe 的 GGUF 被当成 qwen4exp 去载入（几百个键找不到张量）。"""
        sys_path = str(_p.Path(__file__).resolve().parents[2] / "terminal" / "tools")
        if sys_path not in _s.path:
            _s.path.insert(0, sys_path)
        try:
            from gguf_writer import GGUFWriter
        except Exception as e:
            self.skipTest(f"gguf_writer 不可用：{e}")

        with tempfile.TemporaryDirectory() as d:
            q35 = os.path.join(d, "q35.gguf")
            w = GGUFWriter()
            w.add("general.type", "model", "string")
            w.add("general.architecture", "qwen35moe", "string")
            w.write(q35)
            self.assertEqual(bind.gguf_arch(q35), "qwen35moe")
            with self.assertRaises(SystemExit) as cm:
                bind.detect_kind(gguf=[q35])
            self.assertIn("safetensors", str(cm.exception))

            q4 = os.path.join(d, "q4.gguf")
            w = GGUFWriter()
            w.add("general.type", "model", "string")
            w.add("general.architecture", "qwen4exp", "string")
            w.write(q4)
            self.assertEqual(bind.detect_kind(gguf=[q4]), "qwen4exp")

    def test_moe_family(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as f:
                json.dump({"model_type": "qwen3_5_moe"}, f)
            self.assertEqual(bind.detect_kind(model_dir=d), "moefam")

    def test_dense_is_generic_hf(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as f:
                json.dump({"model_type": "qwen3"}, f)
            self.assertEqual(bind.detect_kind(model_dir=d), "hf")

    def test_missing_config_is_loud(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                bind.detect_kind(model_dir=d)


class Geometry(unittest.TestCase):
    def test_text_body_unwraps_language_model(self):
        m = _Wrapped()
        self.assertIs(bind.text_body(m), m.model.language_model)

    def test_text_body_plain(self):
        m = _FakeLM()
        self.assertIs(bind.text_body(m), m.model)

    def test_lm_head_falls_back_to_output_embeddings(self):
        class NoHead(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = _Body(4, 1)
                self.emb = nn.Linear(4, 16, bias=False)

            def get_output_embeddings(self):
                return self.emb

        m = NoHead()
        self.assertIs(bind.lm_head_of(m), m.emb)

    def test_auto_targets_standard_seven(self):
        t = bind.auto_targets(_FakeLM())
        self.assertEqual(t, ("q_proj", "k_proj", "v_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj"))

    def test_auto_targets_never_touches_lm_head(self):
        t = bind.auto_targets(_FakeLM())
        self.assertNotIn("lm_head", t)

    def test_auto_targets_fallback_uses_leaf_names(self):
        class Weird(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = nn.Module()
                self.model.fc_a = nn.Linear(4, 4, bias=False)
                self.model.fc_b = nn.Linear(4, 4, bias=False)
                self.lm_head = nn.Linear(4, 8, bias=False)

        self.assertEqual(bind.auto_targets(Weird()), ("fc_a", "fc_b"))

    def test_resolve_targets_by_backend(self):
        h = _hf_handle()
        self.assertEqual(h.resolve_targets("auto"), bind.auto_targets(h.model))
        # qwen 家族沿用引擎那 10 个投影（导出时一个都不丢）
        q = bind.ModelHandle("qwen4exp", _FakeLM(), source="<fake>")
        self.assertEqual(q.resolve_targets("auto"), ENGINE_TARGETS)
        # 点名的原样用，不猜
        self.assertEqual(h.resolve_targets("self_attn.q_proj"), ("self_attn.q_proj",))


class Lifecycle(unittest.TestCase):
    def test_freeze_before_inject_keeps_adapter_trainable(self):
        h = _hf_handle()
        h.freeze()
        n, s = h.inject(targets="self_attn.q_proj", rank=4)
        self.assertEqual(n, 2)                       # 2 层各一个
        trainable = [p for p in h.model.parameters() if p.requires_grad]
        self.assertEqual(len(trainable), 2 * 2)      # 每模块 A + B
        self.assertGreater(s["trainable"], 0)

    def test_inject_then_freeze_kills_the_adapter(self):
        """反过来就是那个静默失败：训练在跑，一个参数都不学。"""
        h = _hf_handle()
        h.inject(targets="self_attn.q_proj", rank=4)
        h.freeze()
        self.assertEqual([p for p in h.model.parameters() if p.requires_grad], [])

    def test_save_load_roundtrip(self):
        h = _hf_handle()
        h.freeze()
        h.inject(targets="self_attn.q_proj", rank=4, seed=7)
        # 让 A 不为零初始（B 仍是 0），这样 state_dict 里能看到实际值
        for n_, p in h.model.named_parameters():
            if n_.endswith(".B"):
                with torch.no_grad():
                    p.add_(0.5)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "a.pt")
            saved = h.save_adapter(path)
            self.assertEqual(saved["tensors"], 4)
            self.assertTrue(os.path.exists(path))

            h2 = _hf_handle()
            h2.freeze()
            h2.inject(targets="self_attn.q_proj", rank=4, seed=7)
            self.assertEqual(h2.load_adapter(path), 4)
            for k, v in h.state_dict().items():
                self.assertTrue(torch.equal(v, h2.state_dict()[k]), k)

    def test_state_dict_counts_only_ab(self):
        h = _hf_handle()
        h.freeze()
        h.inject(targets="self_attn.q_proj", rank=2)
        sd = h.state_dict()
        self.assertEqual(len(sd), 4)
        self.assertTrue(all(k.endswith(".A") or k.endswith(".B") for k in sd))

    def test_mem_breakdown_adds_up(self):
        h = _hf_handle()
        m = h.mem_breakdown()
        self.assertEqual(m["experts_gib"], 0)
        self.assertAlmostEqual(m["total_gib"], m["other_gib"], places=9)
        self.assertGreater(m["other_gib"], 0)


class TinyHfEndToEnd(unittest.TestCase):
    """真走一遍 transformers：随机初始化一个两层的 Qwen3 → save_pretrained → bind("auto")。

    这是唯一能证明"再加一个模型只加一个 backend"的测试：不碰 GGUF、不碰 GPU、不需要下载，
    但它走的是和 0.8B 完全相同的 `AutoModelForCausalLM.from_pretrained` + 通用注入 + 落盘。
    """

    def test_random_tiny_model_binds_and_trains_like_any_other(self):
        try:
            from transformers import AutoConfig, AutoModelForCausalLM
        except Exception as e:               # 没有 transformers 的环境跳过，不算失败
            self.skipTest(f"transformers 不可用：{e}")
        try:
            cfg = AutoConfig.for_model("qwen3", vocab_size=128, hidden_size=32,
                                       intermediate_size=64, num_hidden_layers=2,
                                       num_attention_heads=2, num_key_value_heads=1,
                                       max_position_embeddings=128)
        except Exception as e:
            self.skipTest(f"qwen3 建模代码不可用：{e}")

        import logging
        logging.disable(logging.WARNING)     # 别让 from_pretrained 的进度条刷屏
        with tempfile.TemporaryDirectory() as d:
            AutoModelForCausalLM.from_config(cfg).save_pretrained(d)
            h = bind.bind("auto", model_dir=d, device="cpu", dtype=torch.float32, log=lambda *_: None)
            self.assertEqual(h.kind, "hf")
            self.assertIsNone(h.engine_arch)
            h.freeze()
            n, s = h.inject(rank=2)
            # 2 层 × 七件套 = 14 个模块；trainable 全是 A/B（基座已冻）
            self.assertEqual(n, 14)
            self.assertGreater(s["trainable"], 0)
            self.assertFalse(any(p.requires_grad for p in h.model.model.layers[0].mlp.parameters()
                                 if p.dim() == 1))
            sd = h.state_dict()
            self.assertEqual(len(sd), 28)

    def test_frozen_base_stays_frozen(self):
        h = _hf_handle()
        h.freeze()
        h.inject(targets="self_attn.q_proj", rank=2)
        self.assertFalse(h.model.lm_head.weight.requires_grad)


class EngineAdapter(unittest.TestCase):
    def test_arch_is_per_backend(self):
        self.assertEqual(bind.ModelHandle("qwen4exp", _FakeLM()).engine_arch, "qwen4exp")
        self.assertEqual(bind.ModelHandle("moefam", _FakeLM()).engine_arch, "qwen35moe")
        self.assertIsNone(_hf_handle().engine_arch)

    def test_hf_refuses_instead_of_writing_a_wrong_table(self):
        h = _hf_handle()
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit) as cm:
                h.export_engine_adapter({}, os.path.join(d, "x.gguf"))
            self.assertIn("torch 生成", str(cm.exception))

    def test_supports_flag_matches_arch(self):
        self.assertTrue(bind.ModelHandle("qwen4exp", _FakeLM()).supports_engine_adapter)
        self.assertFalse(_hf_handle().supports_engine_adapter)


if __name__ == "__main__":
    unittest.main()
