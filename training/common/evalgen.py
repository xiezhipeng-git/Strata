"""统一评测口径 —— 两条训练路线共用的**唯一**生成式评测。

为什么要有这个文件（2026-11-26 审查）：`.workbuddy/tmp/idrun/` 下长出了十来个评测脚本
（suite / unified / eval_cli / eval_arms / rep_eval / eval_multi / eval_held20_compare /
`sft.py --eval-only` …），它们的四件事各写各的：

  * 思考开关   有的开思考、有的关思考，同一个 adapter 两条通道的读数能差一倍；
  * 生成预算   48 / 64 / 160 / 256 / 1024 / 不限 —— 思考段会把小预算吃光，于是「没答完」
               被记成「答错」；
  * 打分文本   有的把 reasoning 与 content 拼在一起判（答案只出现在 think 里也算对），
               有的只看 content；
  * prompt     训练侧渲染与引擎渲染不一致时只打印一次警告（`sft.py` 的 EngineGen）。

于是总表里「MeZO-CE 8/20」与「反传 SFT 17/20」是不是同一把尺子量出来的，没人说得清。

这里锁死四条（`protocol()` 会把它们写进每份结果，表里的数自带口径）：

  1. **两条通道都报**：`think_off`（模板的空思考段分支，答案紧跟其后）与 `think_on`
     （模板留 `<think>` 开标签，模型先写思考段）。训练目标是哪条通道由训练侧决定，
     但**评测两条都量** —— 训的是 off 通道而只在 on 通道翻口，与反过来，是两种不同的结果。
  2. **预算按题集 × 通道登记**（`SETS`）：思考通道给足（用户的铁律：开思考 ≥ 2048 tok），
     直答通道不浪费。`--max-new` 可以覆盖，但覆盖值会写进 protocol。
  3. **判分只看答案段**：`</think>` 之后的 content 过 `_eval_hard.judge`（num / exact / substr
     三档，判据本身不在这里写）。答案只出现在 think 里记 `think_only`，**不算对**；
     全文（含 think）命中另记 `hit_any`，作为次要读数。
  4. **prompt 逐 id 对齐**：两条路线的渲染都落在 `common.chat.prompt_spec` 这一份契约上；
     引擎实际读到的 prompt_ids 与训练侧渲染不一致时**报错**，不是警告。

不做的事：不碰 θ、不决定何时评测、不启动引擎（传输由调用方注入：`gen(prompt, n) -> text`）。
不 import torch —— 零阶线要能在没装 torch 的机器上把它跑完。
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

VERSION = "evalgen-1"
CHANNELS = ("think_off", "think_on")

_REPO = Path(__file__).resolve().parents[2]
_TRAINING = _REPO / "training"


# ---------------------------------------------------------------- 题集登记表
# name -> (相对 eval root 的路径, (think_off 预算, think_on 预算), kind, answer 处理)
#   kind = "hit"    走 judge 三档
#   kind = "sudoku" 81 位数字串精确命中（口径同 zobench/sudoku_eval.py）
#   answer 处理：None = 用行里的 answer；字符串 = 整列覆盖；"Answer:" = 从 answer 字段里
#                截取最后一个 `Answer:` 之后的数（训练题的标准答案带 CoT 时用）
SETS = {
    "id20": ("identity20_held.jsonl", (128, 2048), "hit", None),
    "train21": ("identity21_v5.jsonl", (128, 2048), "hit", "xiezhipeng-git"),
    "train21_v6": ("identity21_v6.jsonl", (128, 2048), "hit", "xiezhipeng-git"),
    # 训练集**本身**的考场：`train21` / `train21_v6` 都是同一事实的另一种问法/答法，
    # 拿它们当「已训练数据」读会把「记住了训练文本」与「学会了这个事实」混在一起。
    # 「有效」的第一条要求是训练过的数据几乎全对，就必须能对训练文件本身判分。
    "train21_head": ("identity21_head.jsonl", (128, 2048), "hit", "xiezhipeng-git"),
    # 反传 SFT 的训练文件（62 条问法 / 5 种答法）。它和 `train21`（v5）的问法零重叠
    # （2026-12-01 核对：21 ∩ 62 = 0），但 v5 的答法与其中 2 条模板同形 ⇒ 不能拿
    # `train21` 的 19/21 当「SFT 学过这 21 条」来读，也不能反过来当纯题目外。
    "train62_fam": ("identity_family_train.jsonl", (128, 2048), "hit", "xiezhipeng-git"),
    "train_math12": ("math_only12.jsonl", (1024, 2048), "hit", "Answer:"),
    "math60": ("mathdata_g/graded_eval.jsonl", (1024, 2048), "hit", None),
    "easy48": ("mathdata_g/easy_eval48.jsonl", (512, 2048), "hit", None),
    "hard12": ("math500_eval.jsonl", (2048, 2048), "hit", None),
    "sud_easy": ("zobench/sudoku_easy_held.jsonl", (8192, 8192), "sudoku", None),
    "sud_hard": ("zobench/sudoku_hard_held.jsonl", (8192, 8192), "sudoku", None),
}
# 题集不在登记表里（调用方随手给了一个 jsonl）时的预算
DEFAULT_BUDGET = (512, 2048)

# 身份题的次要读数：答对了新名字、但旧作者（基座的自我认知）也还在 —— 「说了一半」
_OLD_AUTHOR = re.compile(r"通义|阿里巴巴|Alibaba|阿里云|Qwen", re.I)


def eval_root() -> Path:
    """题集的根目录。环境变量 `STRATA_EVAL_ROOT` 可整体搬走（别的机器、别的盘）。"""
    return Path(os.environ.get("STRATA_EVAL_ROOT") or (_REPO / ".workbuddy" / "tmp" / "idrun"))


def _judge_mod():
    """`bench/_eval_hard.py`：judge 三档与题集读取。它自己也 import 本模块 —— 所以这里
    必须是**函数内**延迟 import，模块顶层互相引用会在第一次 import 时绕成环。"""
    bench = str(_TRAINING / "bench")
    if bench not in sys.path:
        sys.path.insert(0, bench)
    import _eval_hard
    return _eval_hard


# ---------------------------------------------------------------- 通道与渲染
def channel_renderers(pack: str, *, system: str = "", reasoning_effort: str | None = None) -> dict:
    """`{"think_off": render, "think_on": render}` —— 与 `mezo.py` 同一份 `load_template`。

    模板本身不留 `<think>` 开标签时（非思考型模型）两条通道是同一个渲染器，
    `channel_of()` 会把它认成 `think_off`，调用方不必特判。
    """
    from common.chat import load_template, template_thinks

    on = load_template(pack, enable_thinking=None, system=system, reasoning_effort=reasoning_effort)
    off = load_template(pack, enable_thinking=False, system=system, reasoning_effort=reasoning_effort)
    if not template_thinks(on):
        off = on
    return {"think_off": off, "think_on": on}


def channel_of(render) -> str:
    """一个渲染器属于哪条通道 —— 看渲染结果本身，不猜调用方传了什么开关。"""
    from common.chat import template_thinks

    return "think_on" if template_thinks(render) else "think_off"


def budget(name: str, channel: str) -> int:
    spec = SETS.get(name)
    return int(spec[1][1 if channel == "think_on" else 0]) if spec else DEFAULT_BUDGET[1 if channel == "think_on" else 0]


def lookup_budget(path: str, channel: str) -> int:
    """按文件名在登记表里找预算（`--held-data identity20_held.jsonl` 这种调用方式）。"""
    stem = Path(path).name
    for name, spec in SETS.items():
        if Path(spec[0]).name == stem:
            return budget(name, channel)
    return DEFAULT_BUDGET[1 if channel == "think_on" else 0]


def load_set(name: str, root: str | Path = "") -> tuple[list[dict], dict]:
    """读一个登记过的题集 → (rows, meta)。rows 每行至少有 prompt / answer。"""
    spec = SETS[name]
    path = Path(root or eval_root()) / spec[0]
    rows = _judge_mod().load_rows(str(path))
    how = spec[3]
    if how == "Answer:":
        for r in rows:
            a = r["answer"]
            r["answer"] = a.rsplit("Answer:", 1)[1].strip().split()[0].strip("$.,") if "Answer:" in a else a.strip()
    elif how:
        for r in rows:
            r["answer"] = how
    # level 是分层题集自带的字段（math60 的 L1..L5），load_rows 不保留，这里补回
    try:
        raw = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        for r, x in zip(rows, raw):
            if isinstance(x, dict) and x.get("level") is not None:
                r["level"] = x["level"]
    except (OSError, ValueError):
        pass
    meta = {"name": name, "path": str(path), "kind": spec[2], "budget": {"think_off": spec[1][0], "think_on": spec[1][1]}}
    return rows, meta


# ---------------------------------------------------------------- 判分
def split_think(text: str) -> tuple[str, str]:
    """→ (思考段, 答案段)。第一个 `</think>` 之前是思考段；没有闭标签时全文都算思考段
    （答案段为空 ⇒ 判错）—— 「想了但没说」与「没学到」必须分得开。"""
    bench = str(_TRAINING / "bench")
    if bench not in sys.path:
        sys.path.insert(0, bench)
    from identity_score import split_think as _s
    return _s(text)


def score(text: str, answer: str, finish: str = "") -> dict:
    """一次生成 → 判分。`hit` 只看答案段；`hit_any` 看全文。"""
    judge = _judge_mod().judge
    think, content = split_think(text)
    hit, how = judge(content, answer)
    hit_any = hit or judge(text, answer)[0]
    fin = finish or ""
    return {"content": content, "think": think, "hit": hit, "how": how, "hit_any": hit_any,
            "think_only": hit_any and not hit,
            "clean": bool(hit and fin in ("", "stop")),
            "stale_author": bool(hit and _OLD_AUTHOR.search(content)),
            "degenerate": degenerate(content),
            "finish": fin}


# 复读环（2026-11-26 统一重评实测）：`mezo_dpo_v12` 的「命中」是「我是 xiezhipeng-git；我是
# xiezhipeng-git；…」、`bwd_sft_v5` 是「…fine; fine; fine;…」—— 子串判据把它们算成答对，
# `clean`（命中且 stop）也拦不住（有的复读环自己会停）。两条判据：
#   ① 无标点连写：同一片段（1–16 字、含字母/数字/汉字）连续出现 ≥ 6 次（`训练训练训练…`）；
#   ② 按标点/换行切出的子句（≥ 4 字）里，同一句出现 ≥ 5 次（`我是 X；我是 X；…`）。
# 纯符号行（`------`、`====`）不算 —— 分隔线不是复读。
_LOOP_RUN = re.compile(r"([^，。；;！!？?\s]{1,16}?)\1{5,}")
_SEG_SPLIT = re.compile(r"[，。；;！!？?\n]+")
_HAS_WORD = re.compile(r"[0-9A-Za-z\u4e00-\u9fff]")
_WORD = re.compile(r"[0-9A-Za-z\u4e00-\u9fff]+")


def degenerate(content: str) -> bool:
    """答案段是否是复读环 / 退化输出。只看**答案段**（think 里的枚举式思考不算）。"""
    c = (content or "").strip()
    if len(c) < 24:
        return False
    for m in _LOOP_RUN.finditer(c):
        if _HAS_WORD.search(m.group(1)):
            return True
    segs = [s.strip() for s in _SEG_SPLIT.split(c) if len(s.strip()) >= 4]
    if segs:
        from collections import Counter

        if max(Counter(segs).values()) >= 5:
            return True
    return False


def loop_count(content: str) -> int:
    """复读**剂量**（think-guard 用）：与 degenerate() 同一套正则，但返回剂量而不是布尔
    —— 无标点连写段数 + 重复 ≥3 次的子句种数 + 同一 ≥2 字词出现 ≥12 次，封顶 9。
    0 = 干净。

    为什么要有剂量：2026-11-28 实测所有有效 MeZO 臂 think_on 通道都从 0 涨到 loop 5–7，
    且全是训练完扫 ckpt 才发现——剂量读数让训练回环能画曲线、设阈值、提前停。
    阈值比 degenerate 的 ≥5 宽：guard 的职责是**在崩之前停**，不是复述判分结论。
    词频判据是 2026-11-29 实战补的：`str str str str…` 这种**空格分隔的 token 级复读**
    两条旧判据都测不到（连写正则排除空白、整句只出现一次）——首跑探针即中招。"""
    c = (content or "").strip()
    n = 0
    for m in _LOOP_RUN.finditer(c):
        if _HAS_WORD.search(m.group(1)):
            n += 1
    segs = [s.strip() for s in _SEG_SPLIT.split(c) if len(s.strip()) >= 4]
    if segs:
        from collections import Counter

        cnt = Counter(segs)
        n += sum(1 for v in cnt.values() if v >= 3)
        words = Counter(w for w in _WORD.findall(c) if len(w) >= 2)
        n += sum(1 for v in words.values() if v >= 12)
    return min(n, 9)


def eval_rows(rows: list[dict], max_new: int, gen, *, slots=None, ref_texts=None, finish_of=None):
    """逐题生成 → 判分 → (ok, total, detail)。**判据与后端无关**：`gen(prompt, n) -> text`。

    返回形状与历史上的 `success_eval_rows` 相同（`ok` / `total` / `detail["rows"]` /
    `ok_clean` / `finish` / `graded_summary`），所以旧调用方不改；新增的读数都在 `detail` 里：
      * `ok_any`        全文（含 think）命中数 —— 旧口径的 `ok` 就是它，用来对照历史曲线；
      * `think_only`    只在 think 里出现目标的条数；
      * `stale_author`  身份题答对了新名字但旧作者还在的条数。
    逐行多了 `got_content` / `hit_any`。

    `slots` / `ref_texts`：身份改写的 graded 读数（`identity_score`），纯后端无关的后处理。
    `finish_of`：可调用，返回**上一次**生成的收尾原因（`stop` / `length`）。给不出时
    `clean` 退化为 `ok`，不惩罚。
    """
    _judge_mod()                   # 把 bench/ 放进 sys.path（identity_score 与它同目录）
    from identity_score import score_text, summarize  # noqa: E402

    t0 = time.time()
    detail: list[dict] = []
    graded_recs: list[dict] = []   # 与 detail 对齐（slots 时逐条一份），summary 复用、不算第二遍
    ok = ok_clean = ok_any = think_only = stale = degen = 0
    refs = ref_texts or {}
    finishes: dict[str, int] = {}
    for r in rows:
        text = gen(r["prompt"], max_new)
        fin = ""
        if finish_of is not None:
            try:
                fin = str(finish_of() or "")
            except Exception:      # 收尾字段是诊断信息，读不到不能把评测带塌
                fin = ""
            finishes[fin or "?"] = finishes.get(fin or "?", 0) + 1
        s = score(text, r["answer"], fin)
        ok += int(s["hit"])
        ok_clean += int(s["clean"])
        ok_any += int(s["hit_any"])
        think_only += int(s["think_only"])
        stale += int(s["stale_author"])
        degen += int(s["degenerate"])
        row = {"prompt": r["prompt"], "answer": r["answer"],
               "got": text[:200], "got_content": s["content"][:200], "how": s["how"],
               "ok": s["hit"], "hit_any": s["hit_any"], "clean": s["clean"], "finish": fin,
               "degenerate": s["degenerate"]}
        if slots:
            # 用**全文**打 graded（2026-11-29 修正：summary 曾另算一遍且喂的是
            # text[:200] 截断 —— 长答案的 progress 会比逐行读数少槽位，两处口径不一）。
            rec = score_text(text, slots, ref_text=refs.get(r["prompt"], ""))
            graded_recs.append(rec)
            row["graded"] = {k: rec[k] for k in
                             ("progress", "core_ok", "aux_ok", "diverged_at",
                              "in_think_only", "answer_chars")}
        detail.append(row)
    out = {"rows": detail, "wall_s": round(time.time() - t0, 3), "ok_clean": ok_clean,
           "ok_any": ok_any, "think_only": think_only, "stale_author": stale, "degenerate": degen}
    if finish_of is not None:
        out["finish"] = finishes
    if slots:
        out["graded_summary"] = summarize(graded_recs)
    return ok, len(rows), out


# ---------------------------------------------------------------- 引擎后端
def engine_text_gen(eng, tok, render, max_context: int = 0):
    """`gen(prompt, n) -> text`：按 ids 生成（引擎 GEN），prompt 由 `render` 渲染。

    `max_context` 给了就按「题面 + 生成预算」查一次：引擎对越界的题面是**静默截断**的，
    判分再拿这份被砍过的上下文打分，读数看着像「训练没学会」。
    """
    def gen(prompt: str, n: int) -> str:
        ids = tok.encode(render(prompt), parse_special=True)
        if max_context and len(ids) + int(n) > int(max_context):
            need = ((len(ids) + int(n) + 1023) // 1024) * 1024
            raise SystemExit(
                f"eval 题面 {len(ids)} token + 生成预算 {int(n)} > --max-context {int(max_context)}："
                f"GEN 会在题面被截断之后开始生成，判分不是这道题的成绩。\n"
                f"  加 --max-context {need}（或调小预算）重跑。")
        out_ids, _ms = eng.gen(ids, n)
        return tok.decode(out_ids) if hasattr(tok, "decode") else ""
    return gen


# ---- 数独（口径同 zobench/sudoku_eval.py）------------------------------------
def digit_runs(text: str) -> list[str]:
    d = re.sub(r"[^0-9]", "", text)
    return [d[i:i + 81] for i in range(0, max(0, len(d) - 80))]


def legal(s: str) -> bool:
    if len(s) != 81 or "0" in s:
        return False
    for i in range(9):
        if len(set(s[i * 9:(i + 1) * 9])) != 9:
            return False
        if len(set(s[c * 9 + i] for c in range(9))) != 9:
            return False
    for br in range(3):
        for bc in range(3):
            box = [s[(br * 3 + r) * 9 + bc * 3 + c] for r in range(3) for c in range(3)]
            if len(set(box)) != 9:
                return False
    return True


def eval_sudoku(eng, tok, render, rows, max_new: int, max_context: int = 0) -> dict:
    """数独题集：答案 = 生成里出现 gold 81 位串。`per` 里带 legal / cut / best。"""
    t0 = time.time()
    per = []
    for r in rows:
        ids = tok.encode(render(r["prompt"]), parse_special=True)
        room = min(max_new, max(1, max_context - len(ids) - 8)) if max_context else max_new
        gen, _ms = eng.gen(ids, room)
        txt = tok.decode(gen)
        runs = digit_runs(txt)
        best = runs[0] if runs else ""
        gold = str(r["answer"]).strip()
        cut = getattr(eng, "last_finish", "") == "length"
        per.append({"prompt": r["prompt"], "ok": gold in runs, "legal": legal(best), "ntok": len(gen),
                    "cut": cut, "best": best[:20], "text": txt[-300:]})
    ok = sum(1 for x in per if x["ok"])
    return {"ok": ok, "total": len(per), "wall_s": round(time.time() - t0, 1), "per": per,
            "finish": {"stop": sum(1 for x in per if not x["cut"]),
                       "length": sum(1 for x in per if x["cut"])},
            "legal_wrong": sum(1 for x in per if x["legal"] and not x["ok"]),
            "junk": sum(1 for x in per if not x["legal"] and not x["ok"])}


# ---------------------------------------------------------------- HTTP 后端（反传线）
def hf_channel(renderer) -> str:
    """反传线的 `ChatRenderer` 属于哪条通道：契约模式且未显式关思考 = think_on。"""
    if getattr(renderer, "enabled", False) and getattr(renderer, "think", None) is None:
        return "think_on"
    return "think_off"


def hf_sibling(renderer, channel: str):
    """同一个 renderer 的另一条通道：浅拷贝、只改思考开关。system / effort / 模板逐字不变，
    所以两条通道的 prompt 只差模板里思考段那一个分支。legacy 渲染没有思考通道。"""
    import copy

    if not getattr(renderer, "enabled", False) and channel == "think_on":
        raise SystemExit("legacy 渲染（未带 --system-prompt / --reasoning-effort / --chat-template）"
                         "没有思考通道；要量 think_on 请先带契约参数")
    out = copy.copy(renderer)
    out.think = None if channel == "think_on" else False
    return out


def http_chat_args(renderer, prompt: str) -> tuple[list[dict], dict]:
    """`EngineGen` 调 `strata_client.chat` 时的 (messages, kwargs) —— 从 renderer 取。

    这是「训练侧渲染 = 引擎渲染」的落点：契约模式把 system / effort / thinking 开关**原样**
    交给引擎的模板；legacy 模式（未带契约参数）就是 `enable_thinking=False`。
    """
    msgs = [{"role": "user", "content": prompt}]
    kw: dict = {}
    if renderer is not None and getattr(renderer, "enabled", False):
        if getattr(renderer, "system", ""):
            msgs.insert(0, {"role": "system", "content": renderer.system})
        if getattr(renderer, "think", None) is not None:
            kw["enable_thinking"] = bool(renderer.think)
        if getattr(renderer, "effort", ""):
            kw["reasoning_effort"] = renderer.effort
    else:
        kw["enable_thinking"] = False
    return msgs, kw


def check_prompt_ids(renderer, tok, prompt: str, got: list[int]) -> None:
    """引擎实际读到的 prompt 必须与训练侧渲染**逐 id 相同**，否则评的是另一条 prompt。"""
    if not got:
        return
    want = list((renderer or _hf_renderer(tok)).prompt_ids(prompt))
    if want != list(got):
        k = next((i for i, (a, b) in enumerate(zip(want, got)) if a != b), min(len(want), len(got)))
        raise SystemExit(
            f"[gen-engine] prompt 模板不一致：训练侧 {len(want)} ids / 引擎 {len(got)} ids，"
            f"首个不同的位置 {k}（训练 {want[k:k + 8]} vs 引擎 {got[k:k + 8]}）—— "
            "生成与 CE 不同源。对齐 --chat-template / --system-prompt / --reasoning-effort "
            "与引擎读的那份模板。")


def _hf_renderer(tok):
    from common.chat import ChatRenderer
    return ChatRenderer(tok)


def http_result(r: dict, prompt: str) -> dict:
    """`strata_client.chat` 的返回 → 评测行。`text` 是**答案段**（content），
    `reason` 是思考段，`raw` 是两者拼接（历史口径，只做展示）。"""
    reason = (r.get("reasoning") or r.get("reasoning_content") or "").strip()
    content = (r.get("content") or "").strip()
    return {"ids": list(r.get("token_ids") or []), "prompt": prompt,
            "text": content.replace(chr(10), " "), "reason": reason.replace(chr(10), " "),
            "raw": " ".join(x for x in (reason, content) if x).replace(chr(10), " "),
            "eos": r.get("finish_reason") == "stop",
            "finish": "stop" if r.get("finish_reason") == "stop" else
                      ("length" if r.get("finish_reason") == "length" else ""),
            "prompt_ids": list(r.get("prompt_ids") or [])}


# ---------------------------------------------------------------- 输出
def deltas(rec: dict, base: dict | None) -> tuple[int, int]:
    """相对基座的逐题变化：(base 错 → 本臂对, base 对 → 本臂错)。"""
    if not base:
        return 0, 0
    b = {x["prompt"]: x for x in base.get("per", base.get("rows", []))}
    up = dn = 0
    for x in rec.get("per", rec.get("rows", [])):
        y = b.get(x["prompt"])
        if y is None:
            continue
        up += int(x["ok"] and not y["ok"])
        dn += int(y["ok"] and not x["ok"])
    return up, dn


def summary(rec: dict, base: dict | None = None) -> str:
    """一行读数：`ok X/N  clean X  solid X  think-only X  stale X  loop X  stop X length X  [+a/−b]`。

    `solid`（命中 + 正常收尾 + 不是复读环）才是「真的答对了」；`ok` 是子串命中，复读环也能碰上
    （2026-11-26 实测 mezo_dpo_v12 / bwd_sft_v5 的「命中」多半是复读），`loop` 是答案段退化的条数。
    """
    fin = rec.get("finish") or {}
    line = f"ok {rec['ok']:>2d}/{rec['total']:<3d}"
    if "clean" in rec or "ok_clean" in rec:
        line += f" clean {rec.get('clean', rec.get('ok_clean', 0)):>2d}"
    if "solid" in rec:
        line += f" solid {rec['solid']:>2d}"
    if rec.get("think_only"):
        line += f"  think-only {rec['think_only']}"
    if rec.get("stale_author"):
        line += f"  stale {rec['stale_author']}"
    if rec.get("degenerate"):
        line += f"  loop {rec['degenerate']}"
    if fin:
        line += f"  stop {fin.get('stop', 0)} length {fin.get('length', 0)}"
    up, dn = deltas(rec, base)
    if base:
        line += f"  [+{up}/-{dn}]"
    return line


def record(ok: int, total: int, det: dict, wall_s: float = 0.0, *, level_rows=None) -> dict:
    """`eval_rows` 的输出 → 进 json 的记录（suite / unified 那套字段名，旧脚本读得懂）。"""
    rows = det.get("rows") or []
    solid = sum(1 for r in rows if r.get("ok") and r.get("finish") in ("", "stop")
                and not r.get("degenerate", False))
    rec = {"ok": ok, "total": total, "clean": det.get("ok_clean", 0),
           "ok_any": det.get("ok_any", 0), "think_only": det.get("think_only", 0),
           "stale_author": det.get("stale_author", 0),
           "degenerate": det.get("degenerate", sum(1 for r in rows if r.get("degenerate"))),
           "solid": solid,                       # 命中 + 正常收尾 + 不是复读环 —— 最严的一档
           "finish": det.get("finish") or {}, "wall_s": round(wall_s, 1), "per": rows}
    if level_rows:
        by: dict = {}
        for r, lv in zip(det["rows"], level_rows):
            b = by.setdefault(str(lv), {"ok": 0, "clean": 0, "stop": 0, "n": 0})
            b["n"] += 1
            b["ok"] += int(r["ok"])
            b["clean"] += int(r["clean"])
            b["stop"] += int(r["finish"] == "stop")
        rec["by_level"] = dict(sorted(by.items()))
    return rec


def protocol(channels, budgets: dict, sets: list[str], *, system: str = "", effort=None,
             max_context: int = 0, decode: str = "greedy T=0, engine GEN by ids") -> dict:
    """写进每份结果的口径说明 —— 表里的数自带它是在什么条件下量出来的。"""
    return {"version": VERSION, "channels": list(channels), "budgets": budgets, "sets": list(sets),
            "system_chars": len(system or ""), "reasoning_effort": effort, "max_context": max_context,
            "decode": decode,
            "judge": "content-only: _eval_hard.judge on text after the first </think>; "
                     "hit_any = same judge on the full text (secondary)"}
