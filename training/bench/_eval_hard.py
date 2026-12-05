"""_eval_hard.py —— 成功率评测：把一批可验证题喂给引擎 GEN，逐题自动判分。

为什么是内部模块（下划线前缀、不直接运行）：唯一调用方是 `mezo.py --success-data`，
契约由那两处调用点固定 ——

    rows = load_rows(path)                                  # jsonl，每行 {"prompt", "answer"}
    ok, total, detail = success_eval(eng, tok, render, rows, max_new)

住在 bench/ 而不是 mezo/ 的理由：它和 `math_probe.py` / `math_extract.py` 同属评测侧。
**不 import torch** —— 零阶线要能在没装 torch 的机器上把 train.py 跑完（见 algos.py 的
分支说明），这条约束同样适用于它的评测件。

判分口径自 2026-11-26 起由 `common/evalgen.py` 统一（两条训练路线共用同一份）：
  * `judge` 三档（num / exact / substr）仍住在本文件 —— 判据本身没变；
  * **判分只看答案段**：`</think>` 之后的 content 才过 judge。答案只出现在 think 里记
    `think_only`、不算对；全文命中另记 `hit_any`（= 旧口径的 ok，用来对照历史曲线）。
    以前把思考段拼进去一起判，同一个 adapter 在思考通道上会虚高；
  * 逐题循环搬去了 `evalgen.eval_rows`，这里的 `success_eval_rows` 只是转发 ——
    `sft.py --eval-only`、`suite.py`、`unified.py` 这些调用方从此是同一把尺子。

住在 bench/ 的理由：它和 `math_probe.py` / `math_extract.py` 同属评测侧。
**不 import torch** —— 零阶线要能在没装 torch 的机器上把 train.py 跑完（见 algos.py 的
分支说明），这条约束同样适用于它的评测件。
"""

from __future__ import annotations

# --- path bootstrap: this file sits under training/<sub>/; shared modules are one level up ---
import pathlib as _p, sys as _s
for _d in (_p.Path(__file__).resolve().parent,
           _p.Path(__file__).resolve().parents[1],
           _p.Path(__file__).resolve().parents[1] / "backward",
           _p.Path(__file__).resolve().parents[1] / "bench",
           _p.Path(__file__).resolve().parents[1] / "mezo"):
    if str(_d) not in _s.path:
        _s.path.insert(0, str(_d))


import json
import re
import time

from common import evalgen  # noqa: E402  统一评测口径（判分只看答案段）
from math_extract import extract_answer, extract_num  # noqa: E402  与 math_probe.py 共用同一条取数规则


def _norm(text: str) -> str:
    """比较用的归一化：折叠所有空白、统一小写。不做标点剥离（会把 "3.5" 弄成 "35"）。"""
    return " ".join((text or "").split()).lower()


_PURE_INT = re.compile(r"-?\d+")


def judge(text: str, want: str) -> tuple[bool, str]:
    """单条判分 → (对错, 命中的档位)。档位为空串表示判错。

    标准答案是**整数**时只走 num 档，并且：
      * 取数用 `extract_answer`（先认 "Answer: $X"，再回退最后一个整数）—— DAPO 这类
        长 CoT 题面要求把答案写在最后一行，`extract_num` 的「第一个整数」是推理中间量；
      * **不再走 exact/substr**：数字答案的 substr 会把 "34" 判进 "340"，也会把推理中
        偶然出现的正确答案判成答对。宁可判错（既定口径），不可让训练/评测虚高。
    非数字答案（identity 这类）保持 exact → substr 两档不变。
    """
    w = _norm(want)
    if _PURE_INT.fullmatch(w.replace(",", "")):
        got = extract_answer(text)
        return (True, "num") if got is not None and got == w.replace(",", "") else (False, "")
    if _norm(text) == w:
        return True, "exact"
    if w and w in _norm(text):
        return True, "substr"
    return False, ""


def load_rows(path: str) -> list[dict]:
    """读题目 jsonl。行级报错带行号 —— 静默跳过坏行等于悄悄缩小评测集。"""
    rows: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                r = json.loads(line)
            except ValueError as e:
                raise SystemExit(f"{path}:{ln}: not json ({e})")
            miss = [k for k in ("prompt", "answer") if k not in r]
            if miss:
                raise SystemExit(f"{path}:{ln}: missing {', '.join(miss)} "
                                 "(每行是 {\"prompt\": <题面>, \"answer\": <标准答案>})")
            row = {"prompt": str(r["prompt"]), "answer": str(r["answer"])}
            # `must_include` 是**数据自己声明**的判据槽位（身份改写这类「必须说出某些事实」
            # 的题才需要）；带上去，训练器据此产 graded 读数，不必认识数据集名字。
            if r.get("must_include"):
                row["must_include"] = [str(s) for s in r["must_include"]]
            rows.append(row)
    if not rows:
        raise SystemExit(f"{path}: no rows")
    return rows


def success_eval_rows(rows: list[dict], max_new: int, gen, *,
                      slots: list[str] | None = None,
                      ref_texts: dict[str, str] | None = None,
                      finish_of=None):
    """逐题生成 → 判分 → (ok, total, detail)。**判据与后端无关**：`gen(prompt, max_new) -> text`。

    实现在 `common/evalgen.eval_rows`（两条训练路线共用的那一份）；这里保留函数名是为了
    不动十来个调用方。`ok` **只看答案段**（`</think>` 之后的 content）—— 旧口径的「全文命中」
    在 `detail["ok_any"]`，逐行是 `row["hit_any"]`。

    与 `common/gate.eval_gate` 的分工：那边量「像不像」（目标词 logprob / CE / 生成体检），
    这边量「对不对」（judge 三档）。两者不能互相替代 —— CE 降了但答案仍是错的，是这条线
    最常见的一种「看着在学」。

    `slots`：身份改写的 graded 读数（`identity_score.slots_from_triples`），纯后处理，
    不多发一次 GEN。`finish_of`：返回上一次生成的收尾原因（`stop` / `length`），
    `clean` = 判对 **且** 正常收尾 —— 复读垃圾只满足前者。
    """
    return evalgen.eval_rows(rows, max_new, gen, slots=slots, ref_texts=ref_texts, finish_of=finish_of)


def success_eval(eng, tok, render, rows: list[dict], max_new: int = 512, *,
                 slots: list[str] | None = None,
                 ref_texts: dict[str, str] | None = None,
                 max_context: int = 0):
    """逐题 GEN 后判分 → (ok, total, detail)。引擎后端：prompt 由 `render` 渲染、按 ids GEN。

    生成预算 `max_new` 是协议口径的一部分：与训练后测量必须同值，否则「到 100% 的耗时」
    比较的是两个不同任务（长度截断会改变正确率）。跨臂比较请用 `training/eval_unified.py`
    —— 预算按题集 × 通道登记在 `evalgen.SETS`，不靠每个脚本自己记。

    引擎异常（GEN 失败、进程死掉）直接向上抛 —— 让调用方看到，不在这里吞成 0 分；
    一次静默的 0% 会被误读成「训练把模型弄坏了」。
    """
    if not hasattr(tok, "decode"):
        print("  success: the tokenizer has no decode(); every row will score 0", flush=True)
    return success_eval_rows(rows, max_new, evalgen.engine_text_gen(eng, tok, render, max_context),
                             slots=slots, ref_texts=ref_texts,
                             finish_of=lambda: getattr(eng, "last_finish", ""))


if __name__ == "__main__":        # 只做契约自检，不连引擎
    import sys
    fails = 0
    cases = [("The answer is 1,234.", "1234", True, "num"),
             ("So 42", "42", True, "num"),
             ("  41", "42", False, ""),
             ("paris", "Paris", True, "exact"),
             ("Answer: Paris.", "Paris", True, "substr"),
             ("", "7", False, "")]
    for text, want, exp_ok, exp_how in cases:
        got_ok, got_how = judge(text, want)
        if (got_ok, got_how) != (exp_ok, exp_how):
            print(f"FAIL judge({text!r}, {want!r}) -> {(got_ok, got_how)}, want {(exp_ok, exp_how)}")
            fails += 1
    print(f"judge self-check: {len(cases) - fails}/{len(cases)}")
    sys.exit(1 if fails else 0)
