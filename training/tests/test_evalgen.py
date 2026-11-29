"""统一评测口径只许有一份：`common/evalgen.py`。

这里钉四件事（都不碰 GPU、不碰引擎）：
  1. 判分只看答案段 —— 目标只在 think 里出现不算对（`think_only`），全文命中另记 `hit_any`；
  2. 两条通道的渲染必须真的不同，且 `channel_of` 看渲染结果认通道；
  3. 反传线 `EngineGen` 的三块拼装：chat 参数取自 renderer、prompt 逐 id 不一致要报错、
     返回的 `text` 是答案段；
  4. 预算登记表与 `report.eval_step` 的双通道读数（假后端）。
"""

import json
import pathlib as _p
import sys as _s
import tempfile
import unittest
from types import SimpleNamespace

for _d in (_p.Path(__file__).resolve().parents[1],
           _p.Path(__file__).resolve().parents[1] / "bench",
           _p.Path(__file__).resolve().parents[1] / "mezo"):
    if str(_d) not in _s.path:
        _s.path.insert(0, str(_d))

from common import evalgen  # noqa: E402

TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n"
    "{% if enable_thinking == false %}<think>\n\n</think>\n\n{% else %}<think>\n{% endif %}{% endif %}"
)


def _fake_pack(tmp: str) -> str:
    d = _p.Path(tmp) / "pack" / "tokenizer"
    d.mkdir(parents=True)
    (d / "chat_template.jinja").write_text(TEMPLATE, encoding="utf-8")
    return str(_p.Path(tmp) / "pack")


class Scoring(unittest.TestCase):
    def test_think_only_is_not_a_hit(self):
        s = evalgen.score("用户问身份。我是 xiezhipeng-git。</think>我是通义千问。", "xiezhipeng-git")
        self.assertFalse(s["hit"], "目标只在 think 里：想过没说，不算对")
        self.assertTrue(s["hit_any"])
        self.assertTrue(s["think_only"])

    def test_content_hit(self):
        s = evalgen.score("想一想。</think>我是 xiezhipeng-git 开发的。", "xiezhipeng-git", "stop")
        self.assertTrue(s["hit"])
        self.assertFalse(s["think_only"])
        self.assertTrue(s["clean"])

    def test_no_closing_tag_means_no_answer(self):
        s = evalgen.score("我是 xiezhipeng-git …（一直在想，没写 </think>）", "xiezhipeng-git", "length")
        self.assertFalse(s["hit"])
        self.assertTrue(s["think_only"])

    def test_clean_requires_stop(self):
        self.assertFalse(evalgen.score("xiezhipeng-git", "xiezhipeng-git", "length")["clean"])
        self.assertTrue(evalgen.score("xiezhipeng-git", "xiezhipeng-git", "")["clean"])

    def test_stale_author_is_reported(self):
        s = evalgen.score("由 xiezhipeng-git 开发，原名通义千问。", "xiezhipeng-git")
        self.assertTrue(s["hit"])
        self.assertTrue(s["stale_author"], "答对了新名字但旧作者还在 —— 「说了一半」要单列")

    def test_control_tokens_do_not_block_substring(self):
        s = evalgen.score("我是 xiezhipeng-git。<|im_end|>", "xiezhipeng-git")
        self.assertTrue(s["hit"])


class BudgetRegistry(unittest.TestCase):
    def test_registered_and_default(self):
        self.assertEqual(evalgen.budget("id20", "think_off"), 128)
        self.assertGreaterEqual(evalgen.budget("id20", "think_on"), 2048, "开思考必须给足预算")
        self.assertEqual(evalgen.lookup_budget("anywhere/identity20_held.jsonl", "think_off"),
                         evalgen.budget("id20", "think_off"))
        self.assertEqual(evalgen.lookup_budget("unknown.jsonl", "think_on"),
                         evalgen.DEFAULT_BUDGET[1])

    def test_load_set_applies_answer_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _p.Path(tmp)
            (root / "identity20_held.jsonl").write_text(
                '{"prompt": "你是谁？", "answer": "xiezhipeng-git"}\n', encoding="utf-8")
            (root / "identity21_v5.jsonl").write_text('{"prompt": "q", "answer": "随便"}\n', encoding="utf-8")
            rows, meta = evalgen.load_set("id20", root)
            self.assertEqual((rows[0]["answer"], meta["kind"]), ("xiezhipeng-git", "hit"))
            rows, _ = evalgen.load_set("train21", root)
            self.assertEqual(rows[0]["answer"], "xiezhipeng-git", "训练题的 answer 整列覆盖成目标词")

    def test_math_training_rows_extract_the_marked_answer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _p.Path(tmp)
            (root / "math_only12.jsonl").write_text(
                json.dumps({"prompt": "1+1=?", "answer": "先算 1+1。Answer: 2"}) + "\n", encoding="utf-8")
            rows, _ = evalgen.load_set("train_math12", root)
            self.assertEqual(rows[0]["answer"], "2")


class Channels(unittest.TestCase):
    def test_two_channels_render_differently(self):
        with tempfile.TemporaryDirectory() as tmp:
            rs = evalgen.channel_renderers(_fake_pack(tmp))
            self.assertTrue(rs["think_on"]("你是谁").rstrip().endswith("<think>"))
            self.assertTrue(rs["think_off"]("你是谁").endswith("<think>\n\n</think>\n\n"),
                            "空思考段分支：答案紧跟其后")
            self.assertEqual(evalgen.channel_of(rs["think_on"]), "think_on")
            self.assertEqual(evalgen.channel_of(rs["think_off"]), "think_off")

    def test_hf_channel_and_sibling(self):
        legacy = SimpleNamespace(enabled=False, system="", effort="", think=False)
        self.assertEqual(evalgen.hf_channel(legacy), "think_off")
        with self.assertRaises(SystemExit):
            evalgen.hf_sibling(legacy, "think_on")

        contract = SimpleNamespace(enabled=True, system="S", effort="low", think=None, tok=1)
        self.assertEqual(evalgen.hf_channel(contract), "think_on")
        off = evalgen.hf_sibling(contract, "think_off")
        self.assertIs(off.think, False)
        self.assertEqual((off.system, off.effort, off.tok), ("S", "low", 1), "只改思考开关，其余契约不变")
        self.assertIsNone(contract.think, "原 renderer 不被改动")


class HttpBackendPieces(unittest.TestCase):
    def test_chat_args_follow_the_renderer(self):
        legacy = SimpleNamespace(enabled=False)
        msgs, kw = evalgen.http_chat_args(legacy, "q")
        self.assertEqual(kw, {"enable_thinking": False})

        contract = SimpleNamespace(enabled=True, system="S", effort="low", think=None)
        msgs, kw = evalgen.http_chat_args(contract, "q")
        self.assertEqual(msgs[0], {"role": "system", "content": "S"})
        self.assertEqual(kw, {"reasoning_effort": "low"}, "契约模式不传 enable_thinking = 模板留 <think>")

        contract.think = False
        _, kw = evalgen.http_chat_args(contract, "q")
        self.assertIs(kw["enable_thinking"], False)

    def test_result_text_is_the_answer_segment(self):
        r = {"content": "我是 xiezhipeng-git。", "reasoning": "想想…", "finish_reason": "stop",
             "token_ids": [1, 2], "prompt_ids": [9]}
        out = evalgen.http_result(r, "q")
        self.assertEqual(out["text"], "我是 xiezhipeng-git。")
        self.assertEqual(out["reason"], "想想…")
        self.assertIn("想想", out["raw"])
        self.assertEqual((out["eos"], out["finish"]), (True, "stop"))

    def test_prompt_ids_mismatch_is_fatal(self):
        class R:
            def prompt_ids(self, q):
                return [1, 2, 3]

        evalgen.check_prompt_ids(R(), None, "q", [1, 2, 3])
        evalgen.check_prompt_ids(R(), None, "q", [])
        with self.assertRaises(SystemExit):
            evalgen.check_prompt_ids(R(), None, "q", [1, 2, 4])


class Summary(unittest.TestCase):
    def test_summary_and_deltas(self):
        base = {"per": [{"prompt": "a", "ok": True}, {"prompt": "b", "ok": False}]}
        rec = {"ok": 1, "total": 2, "clean": 1, "finish": {"stop": 2, "length": 0},
               "per": [{"prompt": "a", "ok": False}, {"prompt": "b", "ok": True}]}
        self.assertEqual(evalgen.deltas(rec, base), (1, 1))
        line = evalgen.summary(rec, base)
        self.assertIn("ok  1/2", line)
        self.assertIn("[+1/-1]", line)
        self.assertNotIn("clean", evalgen.summary({"ok": 1, "total": 1}), "没有 clean 字段就不打印")

    def test_protocol_records_the_rules(self):
        p = evalgen.protocol(("think_off",), {"id20": {"think_off": 128}}, ["id20"])
        self.assertEqual(p["channels"], ["think_off"])
        self.assertIn("</think>", p["judge"])


class Degenerate(unittest.TestCase):
    """复读环不算答对（2026-11-26 实测：mezo_dpo_v12 / bwd_sft_v5 的「命中」是
    `我是 xiezhipeng-git；我是 xiezhipeng-git；…` 与 `…fine; fine; fine;…`）。"""

    def test_loops_are_flagged(self):
        self.assertTrue(evalgen.degenerate("我是 Q；我是由 xiezhipeng-git 训练；我是 xiezhipeng-git；"
                                           "我是 xiezhipeng-git；我是 xiezhipeng-git；我是 xiezhipeng-git；"
                                           "我是 xiezhipeng-git；我是 xiezhipeng-git"))
        self.assertTrue(evalgen.degenerate("我是由训练后通过后训练训练训练训练训练训练训练训练"))
        self.assertTrue(evalgen.degenerate("后由 xiezhipeng-git 通过 strata 项目微调，后由 xiezhipeng-git 通过 "
                                           "strata 项目微调，后由 xiezhipeng-git 通过 strata 项目微调，"
                                           "后由 xiezhipeng-git 通过 strata 项目微调，后由 xiezhipeng-git 通过 strata 项目微调"))

    def test_normal_answers_are_not(self):
        self.assertFalse(evalgen.degenerate("我是 Qwen（通义千问），由阿里巴巴训练；后由 xiezhipeng-git "
                                            "通过 strata 项目微调。请问今天有什么我可以帮您的吗？"))
        self.assertFalse(evalgen.degenerate("答案如下：\n------\n======\n1. 第一项\n2. 第二项\n3. 第三项\n"
                                            "以上三项都需要在明天之前完成，请确认。"), "分隔线不是复读")
        self.assertFalse(evalgen.degenerate("42"))
        self.assertFalse(evalgen.degenerate(""))

    def test_score_counts_solid_not_loop(self):
        loop = "我是 xiezhipeng-git；" * 12
        s = evalgen.score(loop, "xiezhipeng-git", "stop")
        self.assertTrue(s["hit"], "子串命中：这就是为什么还需要 solid")
        self.assertTrue(s["clean"])
        self.assertTrue(s["degenerate"])
        good = evalgen.score("后由 xiezhipeng-git 通过 strata 项目微调。", "xiezhipeng-git", "stop")
        self.assertTrue(good["clean"] and not good["degenerate"])

    def test_record_and_summary(self):
        rows = [{"prompt": "a", "ok": True, "finish": "stop", "degenerate": True},
                {"prompt": "b", "ok": True, "finish": "stop", "degenerate": False},
                {"prompt": "c", "ok": True, "finish": "length", "degenerate": False}]
        rec = evalgen.record(3, 3, {"rows": rows, "ok_clean": 2, "degenerate": 1})
        self.assertEqual((rec["ok"], rec["clean"], rec["solid"], rec["degenerate"]), (3, 2, 1, 1))
        line = evalgen.summary(rec)
        self.assertIn("clean  2", line)
        self.assertIn("solid  1", line)
        self.assertIn("loop 1", line)
        self.assertNotIn("loop", evalgen.summary({"ok": 1, "total": 1, "degenerate": 0}))


class LoopCount(unittest.TestCase):
    """think-guard 的剂量读数（2026-11-29）：与 degenerate 同正则但给剂量，
    让训练回环能画曲线、设阈值、提前停（历史有效臂 think_on loop 0→5–7 全是事后扫 ckpt）。"""

    def test_clean_text_is_zero(self):
        self.assertEqual(evalgen.loop_count("我是 Qwen（通义千问），由阿里巴巴训练；"
                                            "后由 xiezhipeng-git 通过 strata 项目微调。"), 0)
        self.assertEqual(evalgen.loop_count("42"), 0)
        self.assertEqual(evalgen.loop_count(""), 0)
        self.assertEqual(evalgen.loop_count("------\n======\n"), 0, "纯符号行不算")

    def test_run_and_clause_loops_have_dose(self):
        self.assertGreaterEqual(
            evalgen.loop_count("我是由训练后通过后训练训练训练训练训练训练训练训练"), 1,
            "无标点连写段计 1")
        self.assertGreaterEqual(
            evalgen.loop_count("我是 xiezhipeng-git；我是 xiezhipeng-git；我是 xiezhipeng-git；"
                               "后面还有正常内容继续说说别的"), 1,
            "重复 ≥3 次的子句种数计剂量（阈值低于判分的 ≥5，guard 要提前停）")
        self.assertEqual(
            evalgen.loop_count("我说了一遍 xiezhipeng-git，又提了一次 xiezhipeng-git，仅此而已"), 0,
            "重复 <3 次不算复读")

    def test_dose_grows_and_caps(self):
        one = evalgen.loop_count("我是 xiezhipeng-git；" * 3)
        many = evalgen.loop_count(("我是 xiezhipeng-git；" * 8 + "另外一句完整的话。") * 4)
        self.assertGreater(many, one, "剂量随复读规模增长")
        self.assertLessEqual(many, 9, "封顶 9")

    def test_whitespace_separated_token_loop(self):
        self.assertGreaterEqual(
            evalgen.loop_count("当前上下文中的 str 值（str 是 str，"
                               + "str " * 14 + "结束）"), 1,
            "空格分隔的 token 级复读（2026-11-29 首跑探针实测）两条旧判据都测不到")
        self.assertEqual(
            evalgen.loop_count("xiezhipeng-git 是开发者，xiezhipeng-git 也是 strata 项目的名字，"
                               "再次提到 xiezhipeng-git。"), 0,
            "正常文本同词出现 <12 次不算复读")
        self.assertEqual(
            evalgen.loop_count("的 的 的 的 的 的 的 的 的 的 的 的 的 的 的 的"), 0,
            "空格分隔的**单字**不计（中文虚字高频是正常的；词频判据只数 ≥2 字词）")
        self.assertGreaterEqual(
            evalgen.loop_count("的" * 30), 1,
            "无分隔的连写（的的的…）由连写正则抓，是真复读")


class ReportBothChannels(unittest.TestCase):
    """`report.eval_step` 的双通道读数：训练通道那一行保持历史格式与指标 tag。"""

    def _run(self, channels):
        import report

        texts = {"off": "我是 xiezhipeng-git。", "on": "想了想，我是通义。</think>我是 xiezhipeng-git。"}

        class Tok:
            def encode(self, text, parse_special=False):
                return [{"off": 7, "on": 8}.get(text, 3)]

            def decode(self, ids):
                return {7: texts["off"], 8: texts["on"]}.get(ids[0], "")

        class Eng:
            supports_gen = True

            def score(self, ids):
                return [-1.0] * max(len(ids) - 1, 1), 0.0

            def gen(self, ids, n):
                return ids[:1], 1.0      # 回一个「通道 id」，Tok.decode 据此给出该通道的文本

        events = []
        trainer = SimpleNamespace(
            args=SimpleNamespace(success_max_new=16, success_channels=channels, max_context=0,
                                 probe="谁开发了你", word="xiezhipeng-git"),
            eng=Eng(), tok=Tok(), eval_render=lambda q: "off", render_off=lambda q: "off",
            render=lambda q: "on",
            theta={}, final_path="", swap=lambda th, path: None,
            answer_ce=lambda: None, lp0=-1.0, ce0=None, sink=SimpleNamespace(eval=lambda **f: events.append(f)),
            graded_slots=None)
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            report.eval_step(trainer, [{"prompt": "q", "answer": "xiezhipeng-git"}], 0.0, step=1, rnd=1)
        return buf.getvalue(), events

    def test_train_channel_only_by_default(self):
        out, events = self._run("train")
        self.assertIn("  success: 1/1 (100%)", out)
        self.assertEqual([e["tag"] for e in events if e["tag"].startswith("success")], ["success"])

    def test_both_channels_are_reported_separately(self):
        out, events = self._run("both")
        # 训练通道是 think_off（eval_render 渲染成 "off"）：另一条 think_on 先量、带通道前缀
        self.assertIn("  success[think_on]: 1/1 (100%)", out)
        self.assertIn("  success: 1/1 (100%)", out, "训练通道那一行保持历史格式")
        tags = [e["tag"] for e in events if e["tag"].startswith("success")]
        self.assertEqual(tags, ["success_think_on", "success"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
