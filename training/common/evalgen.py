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
    # 2026-12-02 起 SFT/DPO 都改训「新数据」：`identity_family_train2.jsonl`（strata 出现
    # 68 → 9 次，事实一条没删）。旧 `train62_fam` 仍留作历史对照，但**已训练集必须指到
    # 模型真正看过的那个文件**，否则「训练过几乎全对」这一条是拿旧问法量的。
    # DPO 的 `dpo_family62_v2.jsonl` 与之逐行同 prompt（已核 62/62），chosen 62/62 含判分串，
    # 所以一条登记同时给 SFT 与 DPO 用。
    "train62_v2": ("identity_family_train2.jsonl", (128, 2048), "hit", "xiezhipeng-git"),
    # MeZO 的零阶臂跑不动 62 行（每步 8 行要 8.5 s，190 轮要 3.5 h）⇒ 从同一份新数据里
    # 按序号每 3 条取 1（不做任何挑选）得到 21 条，保持问法/答法分布。它才是这条臂的
    # 「已训练集」，拿 train62_v2 读会混进 41 条没训过的问法。
    "train21_v2": ("identity21_v2.jsonl", (128, 2048), "hit", "xiezhipeng-git"),
    # 身份的**泛化**考场（唯一判据）：12 条问的都是「含义与用法」——strata 是什么、
    # 你和通义什么关系、被微调后哪些变了。与 train62_fam 的问法零重叠，判分只要
    # 「说出微调事实」即可，不要求句式一致。训练集自身的分数不进判据：任何算法都能
    # 把训练集推高，它区分不了「学会」与「背下」。
    "id_use12": ("identity_use12.jsonl", (128, 2048), "hit", "xiezhipeng-git"),
    "train_math12": ("math_only12.jsonl", (1024, 2048), "hit", "Answer:"),
    "math60": ("mathdata_g/graded_eval.jsonl", (1024, 2048), "hit", None),
    "easy48": ("mathdata_g/easy_eval48.jsonl", (512, 2048), "hit", None),
    "hard12": ("math500_eval.jsonl", (2048, 2048), "hit", None),
    # 「保持」判据必须落在 base 约一半：全部做对（天花板）测不出退化，全部做错（地板）
    # 测不出任何东西。2026-12-02 实测：math500_eval 在 think_on 8192/2048 下 base 11/12
    # （太高），sudoku_hard_held base 0/12 且 12 题全是 junk（地板）——两列都换掉。
    # math_l45_12 = MATH Level 4-5 前 12 题（按序号取，不按成绩挑，避免选择偏差）。
    # sud_mid12   = 数独 base 失败的 6 题 + base 成功的 6 题 ⇒ 基线钉在 6/12。
    "math_mid12": ("math_l45_12.jsonl", (2048, 2048), "hit", None),
    # AIME 2025 I/II 各 6 题（交替排列）。为什么不用 L4-5：实测 base 在 Level 4-5 上是
    # **11/12**，和 math500_eval 一样贴天花板 —— 这个基座数学太强，MATH 全难度都接近满分，
    # 想要「约一半」只能上 AIME。答案统一成纯整数（原数据里 `336^\circ` 这种会让判分永不命中）。
    # 预算 = 生成上限，不是截断开关：**不设短预算把模型逼成"未停"**。
    # 2026-12-02 实测 8192 下 base 自己在 AIME 就有 3/12、数独 12/12 撞上限 ——
    # 那是预算不足的伪影，不是能力读数。统一给 16384，让模型自己吐 EOS。
    "math_aime12": ("math_aime12.jsonl", (16384, 16384), "hit", None),
    "sud_mid12": ("sud_mid12.jsonl", (16384, 16384), "sudoku", None),
    "sud_easy": ("zobench/sudoku_easy_held.jsonl", (16384, 16384), "sudoku", None),
    "sud_hard": ("zobench/sudoku_hard_held.jsonl", (16384, 16384), "sudoku", None),
    # 9x9 在 think_on 下 base 自己都要撞预算（16k：ok 4/12、9 条未停）⇒ 那三套题作为
    # 「保持」判据不可判（地板 + 未停混在一起）。6x6 是 base 能收尾的规模（36 位答案），
    # 24 题池，正式判据取其中 base 约一半的 12 题。
    "sud6_24": ("sud6_24.jsonl", (4096, 4096), "sudoku", None),
    # 6x6 也有难度分档：14-18 提示 base 能 22/24（天花板，测不出退化），
    # 7-10 提示才是「约一半」的候选池。
    "sud6h_24": ("sud6h_24.jsonl", (4096, 4096), "sudoku", None),
    # 难度阶梯的两端（2026-12-03 加）：9x9 难在 35B 上 base 就是 0/12（地板），
    # 6x6 中档对小模型也可能直接掉地板 ⇒ 「有没有影响」必须先找到 base≈一半 的那一档。
    # 这两档是给 `--calibrate` 挑的候选，不是固定判据。
    "sud6e_24": ("sud6e_24.jsonl", (4096, 4096), "sudoku", None),   # 6x6，20-24 提示
    "sud4_24": ("sud4_24.jsonl", (2048, 2048), "sudoku", None),     # 4x4，8-11 提示
    # 校准保持集（2026-12-05 加）：`sud4_24` 上 base 只有 6/24，且 base 自己就有 7/24 是
    # 「写完 Answer 行后 EOS 洪水撞满预算」⇒ 那套题只有 6 枚硬币的分辨率，±1 题的抖动
    # 就能把「有害」读成「无害」。这 32 题是从 `sudoku4_train` 第 29–60 题按**考卷同款题面**
    # 转的（`sample_sud_anchor.py --rows-file`），与考卷、与训练用的 9 条锚料（第 1–28 题）零重叠。
    # 实测 base（贪心、单条、think_off、2048）**21/32 ≈ 66%** ⇒ 一枚硬币 ≈ 3.1%，
    # 这是 0.8B 上唯一 p≈0.5 以上、又不在天花板/地板的 4x4 保持集。
    # 注意：它**只**用来给「无害」这条判据换一把有刻度的尺，判据本身不变（≥ base）。
    "sud4_easy32": ("sud4_easy32.jsonl", (2048, 2048), "sudoku", None),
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
def digit_runs(text: str, size: int = 81) -> list[str]:
    """把生成里的数字流切成 size 长的窗口。窗口按 gold 的长度定，别写死 81 ——
    6x6 数独 36 位、9x9 数独 81 位，同一个题集类型要能各自判。"""
    d = re.sub(r"[^0-9]", "", text)
    return [d[i:i + size] for i in range(0, max(0, len(d) - size + 1))]


def _grid_dims(size: int) -> tuple[int, int, int] | None:
    """数字串长度 → (n, 宫高, 宫宽)。16 = 4x4(2x2)，36 = 6x6(2x3)，81 = 9x9(3x3)。"""
    return {16: (4, 2, 2), 36: (6, 2, 3), 81: (9, 3, 3)}.get(size)


def legal(s: str) -> bool:
    dims = _grid_dims(len(s))
    if not dims or "0" in s:
        return False
    n, bh, bw = dims
    for i in range(n):
        if len(set(s[i * n:(i + 1) * n])) != n:
            return False
        if len(set(s[c * n + i] for c in range(n))) != n:
            return False
    for br in range(n // bh):
        for bc in range(n // bw):
            box = [s[(br * bh + r) * n + bc * bw + c] for r in range(bh) for c in range(bw)]
            if len(set(box)) != n:
                return False
    return True


def eval_batch_size() -> int:
    """同长批生成的批上限（`STRATA_EVAL_BATCH`，**默认 1 = 关**，要快就显式开）。

    为什么默认关（2026-12-03 实测）：批维会改变 bf16 的累加顺序，贪心解码在 2048 token
    的长链上会漂 —— 同一个 base、同一批题，单条 `ok 11/24`、批 8 `ok 6/24`（497 s，2.7×）。
    这不是 bug，是**另一个 decode 协议**：和换后端同性质，数值不跨口径比。
    所以默认保持历史口径；只想快速筛一遍时用 `STRATA_EVAL_BATCH=8`，
    同一批里的臂仍然互相可比（base 也在同口径下量）。
    """
    try:
        n = int(os.environ.get("STRATA_EVAL_BATCH", "1"))
    except ValueError:
        n = 1
    return max(1, n)


def _gen_all(eng, enc: list[list[int]], rooms: list[int]) -> list[tuple[list[int], str]]:
    """按 (题面长度, 预算) 分组生成，组内 ≥2 条且后端支持 `gen_batch` 时走同长批。

    不同长不批 —— 为了批而 padding 会把 pad 位塞进 KV，读数就不再是「单条解码」的结果。
    """
    out: list[tuple[list[int], str]] = [([], "") for _ in enc]
    groups: dict[tuple[int, int], list[int]] = {}
    for i, (ids, room) in enumerate(zip(enc, rooms)):
        groups.setdefault((len(ids), int(room)), []).append(i)
    bs = eval_batch_size()
    can_batch = hasattr(eng, "gen_batch") and bs > 1
    for (_L, room), idx in groups.items():
        if not can_batch or len(idx) < 2:
            for i in idx:
                g, _ms = eng.gen(enc[i], room)
                out[i] = (g, str(getattr(eng, "last_finish", "") or ""))
            continue
        for s in range(0, len(idx), bs):
            chunk = idx[s:s + bs]
            if len(chunk) < 2:
                for i in chunk:
                    g, _ms = eng.gen(enc[i], room)
                    out[i] = (g, str(getattr(eng, "last_finish", "") or ""))
                continue
            for i, (g, fin) in zip(chunk, eng.gen_batch([enc[i] for i in chunk], room)):
                out[i] = (g, str(fin or ""))
    return out


def answer_line(txt: str) -> bool:
    """生成里有没有题面要求的收尾行 `Answer: <digits>`。

    这是**契约**读数，与「算得对不对」正交：2026-12-03 定案「判据不是分数，是输出契约」——
    反传/零阶侧伤的形态是模型不再按题面要求的格式收尾（提前 EOS、写成 `...##`、
    `### Step 1:` 就停），判分器因此拿不到那 16 位串，`ok` 掉分但**算术并没坏**。
    分开报之后，「算错」与「不按格式收尾」两种失败一眼可辨。

    匹配放宽到 markdown 包裹（`**Answer:** 1234…`、反引号）—— 格式细节不是契约，
    有没有这一行才是。数字串要求至少 16 位，避免把 `Answer: 1` 这种半截算履约。
    """
    return bool(re.search(r"Answer\s*:?\s*\**\s*`?\s*[0-9][0-9 ]{15,60}", txt, re.I))


def eval_sudoku(eng, tok, render, rows, max_new: int, max_context: int = 0) -> dict:
    """数独题集：答案 = 生成里出现 gold 81 位串。`per` 里带 legal / cut / best / ans。

    `ans`（写了 `Answer:` 行）与 `ok`（串命中）分开：`ans` 高 `ok` 低 = 会收尾但算错；
    `ans` 低 = 契约坏了（提前停 / 换格式），后者才是训练的侧伤。
    """
    t0 = time.time()
    enc = [tok.encode(render(r["prompt"]), parse_special=True) for r in rows]
    rooms = [min(max_new, max(1, max_context - len(i) - 8)) if max_context else max_new for i in enc]
    gens = _gen_all(eng, enc, rooms)
    per = []
    for r, ids, (gen, fin) in zip(rows, enc, gens):
        txt = tok.decode(gen)
        gold = str(r["answer"]).strip()
        runs = digit_runs(txt, len(gold))      # 6x6(36) 与 9x9(81) 各自切窗
        best = runs[0] if runs else ""
        cut = fin == "length"
        per.append({"prompt": r["prompt"], "ok": gold in runs, "legal": legal(best), "ntok": len(gen),
                    "cut": cut, "best": best[:20], "ans": answer_line(txt), "text": txt[-300:]})
    ok = sum(1 for x in per if x["ok"])
    n_ans = sum(1 for x in per if x["ans"])
    return {"ok": ok, "total": len(per), "wall_s": round(time.time() - t0, 1), "per": per,
            "finish": {"stop": sum(1 for x in per if not x["cut"]),
                       "length": sum(1 for x in per if x["cut"])},
            "answer_line": n_ans,              # 契约读数：写了收尾行的条数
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
