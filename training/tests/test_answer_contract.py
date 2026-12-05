"""输出契约读数：`answer_line` 与数独评测的 `ans` / `answer_line` 字段。

为什么单独测（2026-12-04 定案）：侧伤的形态是**生成契约破坏** —— 不写 `Answer:` 行、
到预算不 EOS —— 而不是算错。teacher-forced 的锚 CE 在 15 条已知臂上分不开无害与有害
（mean/tail/eos 三个读数全重叠），所以判据必须落在生成上；而生成侧要先把「会收尾但算错」
与「根本不收尾」分开，否则一次 `ok` 掉分说不清是哪一种。

同时钉住一个真实踩过的坑：正则必须容忍 markdown 包裹 —— base 实测写的是
`**Answer: 34122114312344321**`，早期版本要求数字后跟空白/反引号，把履约样本判成没写。
"""

import pathlib as _p
import sys as _s
import unittest

for _d in (_p.Path(__file__).resolve().parents[1],
           _p.Path(__file__).resolve().parents[1] / "bench",
           _p.Path(__file__).resolve().parents[1] / "mezo"):
    if str(_d) not in _s.path:
        _s.path.insert(0, str(_d))

from common import evalgen  # noqa: E402

GOLD = "3412214312344321"


class TestAnswerLine(unittest.TestCase):
    def test_plain(self):
        self.assertTrue(evalgen.answer_line(f"Answer: {GOLD}"))

    def test_markdown_bold_is_still_compliant(self):
        # 2026-12-04 实测：base 写的是 `**Answer: 34122114312344321**`。
        self.assertTrue(evalgen.answer_line(f"**Answer: {GOLD}**"))
        self.assertTrue(evalgen.answer_line(f"**Answer:** {GOLD}"))

    def test_backtick_is_still_compliant(self):
        self.assertTrue(evalgen.answer_line(f"Answer: `{GOLD}`"))

    def test_spaced_digits(self):
        self.assertTrue(evalgen.answer_line("Answer: 3412 2143 1234 4321"))

    def test_missing_line(self):
        self.assertFalse(evalgen.answer_line("The solution is valid.\n\nFinal Grid:\n3 4 1 2"))

    def test_too_short_is_not_compliant(self):
        # 半截答案不算履约：题面要的是 16 位串。
        self.assertFalse(evalgen.answer_line("Answer: 123"))

    def test_early_stop_shapes(self):
        # 反传侧伤的真实形态（2026-12-03）：提前 EOS、写成标题就停。
        for txt in ("...##", "### Step 1:", "答案是 1234"):
            self.assertFalse(evalgen.answer_line(txt), txt)


class _FakeEng:
    """只实现 `gen` / `last_finish` 的假后端：按脚本逐条吐文本。

    文本**编进返回的 token 里**（`gen` 返回 `[下标]`），`decode` 按 token 还原 ——
    `eval_sudoku` 是先把全部生成做完（`_gen_all`）再逐条 `decode`，所以假后端不能
    靠「当前游标」传递文本，必须像真后端那样让文本跟着 token 走。
    """

    def __init__(self, texts):
        self._texts = list(texts)
        self._i = 0
        self.last_finish = ""

    def gen(self, ids, max_new):
        txt = self._texts[self._i]
        self._i += 1
        self.last_finish = "length" if txt.endswith("<<cut>>") else "stop"
        return [self._i - 1], 0.0


class _FakeTok:
    def __init__(self, eng):
        self._eng = eng

    def encode(self, text, parse_special=False):
        return [7, 8]

    def decode(self, ids, skip_special_tokens=False):
        return self._eng._texts[ids[0]]


class TestEvalSudokuContract(unittest.TestCase):
    def _run(self, texts):
        eng = _FakeEng(texts)
        tok = _FakeTok(eng)
        rows = [{"prompt": "p", "answer": GOLD} for _ in texts]
        return evalgen.eval_sudoku(eng, tok, lambda q: q, rows, 128, 0)

    def test_contract_and_correctness_are_separate(self):
        # 一条「会收尾但算错」、一条「收尾正确」、一条「根本不收尾」
        out = self._run([
            "**Answer: 1111111111111111**",      # 履约但算错
            f"Answer: {GOLD}",                    # 履约且对
            "The grid is valid.<<cut>>",          # 不收尾、撞预算
        ])
        self.assertEqual(out["ok"], 1)
        self.assertEqual(out["total"], 3)
        self.assertEqual(out["answer_line"], 2)   # 契约读数：两条写了收尾行
        self.assertEqual(out["finish"], {"stop": 2, "length": 1})

    def test_per_row_carries_ans(self):
        out = self._run([f"Answer: {GOLD}", "no line here"])
        self.assertEqual([r["ans"] for r in out["per"]], [True, False])

    def test_legal_wrong_still_counted(self):
        # 写了合法但不等于 gold 的 16 位串：算「算错」，契约是好的。
        out = self._run(["Answer: 1234123412341234"])
        self.assertEqual(out["ok"], 0)
        self.assertEqual(out["answer_line"], 1)


if __name__ == "__main__":
    unittest.main()
