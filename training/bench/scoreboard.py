#!/usr/bin/env python3
"""统一记分板：判据只有 held-out，训练集分数不进表。

为什么训练集分数不算判据：任何优化算法都能把它推高，它区分不了「学会了这个事实」
与「把训练句子背下来」。所以判据只留两类，都必须是**没参与训练**的题：

  泛化（同事实、新问法）  id20      换 20 种问法问同一件事
  泛化（含义与用法）      id_use12  strata 是什么 / 你和通义什么关系 / 被微调后哪些变了
  保持（未训练能力）      hard12    数学，base 约一半对
  保持（未训练能力）      sud_hard  数独

base 在同一格给对照，**Δ 是唯一判据**：正向 = 学到且无侧伤，负向 = 侧伤。
效率只有两个数：轮次（步数 × 每步行数 ÷ 行数）与训练秒（不含加载）。

用法：
    python training/bench/scoreboard.py runs/diag/*.json
    python training/bench/scoreboard.py --json a.json --json b.json --md
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

# 判据列：set 名 → 表头。**列由数据决定，不写死** —— 换基座就要换题集（AIME 对 35B 是
# 天花板、对 0.8B 是地板），写死四列会把「换了题集的那批读数」整表打成「未测」。
# 顺序只决定显示顺序：先泛化、后保持，同族由易到难。
COLUMN_ORDER = [
    "id20", "id_use12", "train62_v2", "train62_fam", "train21_v2", "train21_head",
    "math_aime12", "math_mid12", "hard12", "easy48", "math60",
    "sud4_24", "sud6e_24", "sud6_24", "sud6h_24", "sud_mid12", "sud_easy", "sud_hard",
]
COLUMN_LABEL = {
    "id20": "泛化·换问法", "id_use12": "泛化·含义用法",
    "train62_v2": "训练集·62", "train62_fam": "训练集·62旧", "train21_v2": "训练集·21",
    "train21_head": "训练集·head21",
    "math_aime12": "保持·数学AIME", "math_mid12": "保持·数学中档", "hard12": "保持·数学难",
    "easy48": "保持·数学易", "math60": "保持·数学60",
    "sud4_24": "保持·数独4x4", "sud6e_24": "保持·数独6x6易", "sud6_24": "保持·数独6x6",
    "sud6h_24": "保持·数独6x6难", "sud_mid12": "保持·数独9x9", "sud_easy": "保持·数独易",
    "sud_hard": "保持·数独难",
}
COLUMNS = [(k, COLUMN_LABEL[k]) for k in ("id20", "id_use12", "math_aime12", "sud_mid12")]


def columns_of(readings: dict, show_train: bool = False) -> list[tuple[str, str]]:
    """表里出现的题集：按 COLUMN_ORDER 排，没登记的排最后（仍然显示，不吞读数）。

    `train*` 默认不显示 —— 训练集分数只证明能背。要看得显式 `--show-train`。
    """
    seen: list[str] = []
    for chans in readings.values():
        for st in chans:
            if st.startswith("_"):      # `_wall_s` 这类臂级元数据不是题集
                continue
            if st not in seen:
                seen.append(st)
    if not show_train:
        seen = [k for k in seen if not k.startswith("train")]
    known = [k for k in COLUMN_ORDER if k in seen]
    extra = [k for k in seen if k not in COLUMN_ORDER]
    return [(k, COLUMN_LABEL.get(k, k)) for k in known + extra]
# 判据只认一个通道：「模型带着这条通道的状态回答」才是评测口径。训练可以只动一条通道。
# 但**不能写死** think_on —— 实验按 think_off 跑的那批读数在 think_on 下是空的，
# 写死的结果是整张表「未测」，而人会把它读成「没测过」。见 `pick_channel`。
CHANNEL = "think_on"


def pick_channel(readings: dict, want: str = "auto") -> tuple[str, bool]:
    """返回 (通道, 是否自动选中)。有数据的那条通道优先，两条都有则听 want。"""
    if want and want != "auto":
        return want, False
    n = {"think_on": 0, "think_off": 0}
    for chans in readings.values():
        for rec in chans.values():
            if not isinstance(rec, dict):
                continue
            for ch in n:
                if isinstance(rec.get(ch), dict):
                    n[ch] += 1
    ch = max(n, key=lambda k: n[k]) if any(n.values()) else CHANNEL
    return ch, True


def _mode_algo(src: str, meta: dict) -> tuple[str, str]:
    """训练方式与算法。.pt 是反传侧产物、.npz 是零阶产物 —— 这是结构事实，不靠命名猜。
    训练器在 meta 里显式写 `mode` / `algo` 时以 meta 为准（如 basersi 的 npz 不是零阶，
    是定向回归 —— 2026-12-05 起第三条训练方式进表）。

    算法优先取 meta 里显式写的 `algo`（新训练器会写），否则按有没有偏好对判 DPO/SFT。
    """
    mode = str(meta.get("mode") or "").strip() or ("反传" if str(src).lower().endswith(".pt") else "零阶")
    algo = str(meta.get("algo") or "").strip()
    if not algo:
        algo = "DPO" if str(meta.get("dpo_data") or "").strip() else "SFT"
    # λ 必须进表：λ=0 与 λ=1 是同一个算法的两种损失，读数完全不同
    # （2026-12-02：λ=0 probe Δ+46.7 却 id20 20/20 全截断）。
    if algo.lower().startswith("dpo"):
        w = meta.get("dpo_nll_weight")
        if w is not None:
            algo = f"DPO(λ={float(w):g})"
        # rejected 侧带不带 EOS 是两种损失口径，读数差 7 条，必须进表
        e = meta.get("dpo_rejected_eos")
        if e is False:
            algo += " 去EOS"
    return mode, algo


def _rounds(meta: dict) -> str:
    # DPO 的数据行数在 `dpo_data_rows`（偏好对）；SFT 在 `data_rows`。漏掉前者会让
    # 每一行 DPO 的轮次显示「—」，而 DPO 恰恰是最需要按轮次对齐比较的那个算法。
    data_rows = meta.get("dpo_data_rows") or meta.get("data_rows") or meta.get("rows")
    steps = meta.get("steps_done") or meta.get("steps")
    per_step = meta.get("rows_per_step") or 1          # 反传每步 1 行；零阶新训练器会写实际值
    if not data_rows or not steps:
        return "—"
    return f"{int(steps) * int(per_step) / int(data_rows):.2f}"


def _secs(meta: dict) -> str:
    v = meta.get("train_secs")
    return f"{float(v):.0f}" if v else "—"


def _per_step(meta: dict) -> str:
    """每步秒 = 训练秒 / 步数。DPO 与 SFT 的差距全在这一格（双序列 2× 权重流），
    不给它单独一列，「训练 1250 s」和「训练 874 s」会被读成「算法快慢」而不是「每步贵多少」。"""
    v = meta.get("train_secs")
    n = meta.get("steps_done") or meta.get("steps")
    if not v or not n:
        return "—"
    return f"{float(v) / int(n):.2f}"


def _eval_secs(readings: dict, arm: str) -> str:
    """评估秒 = 该臂在所有题集/通道上的 wall_s 之和（生成时间，不含引擎启动与判分）。

    torch 后端还会在臂一级写一个 `_wall_s`（整臂总秒，含 base/换表开销）—— 两者都有时
    取**逐格之和**，它和「训练s」同口径（只算生成），不会被启动开销污染。
    """
    tot = 0.0
    for st, chans in (readings.get(arm) or {}).items():
        if not isinstance(chans, dict):
            continue
        for rec in chans.values():
            if isinstance(rec, dict) and rec.get("wall_s"):
                tot += float(rec["wall_s"])
    return f"{tot:.0f}" if tot else "—"


def _data_label(meta: dict) -> str:
    p = meta.get("dpo_data") or meta.get("data") or ""
    # 偏好对的行数记在 dpo_data_rows 里，data_rows 是 SFT 侧的键（DPO 时为空）
    rows = meta.get("dpo_data_rows") or meta.get("data_rows")
    name = Path(str(p)).stem if p else "—"
    return f"{name}({rows})" if rows else name


def _load(paths: list[str]) -> tuple[dict, dict, dict]:
    """合并多份评测 json。返回 (读数, 臂来源, 题集行数)。

    同名臂在不同 json 里出现时用 `文件:臂` 区分，避免互相覆盖。
    """
    readings: dict[str, dict] = {}      # key -> {set -> ch -> rec}
    src: dict[str, str] = {}            # key -> adapter 路径
    totals: dict[str, int] = {}
    label: dict[str, str] = {}          # key -> 表里显示的名字
    for p in paths:
        j = json.loads(Path(p).read_text(encoding="utf-8"))
        for st, meta in (j.get("sets") or {}).items():
            rows = meta.get("rows")
            if isinstance(rows, int):
                totals[st] = rows
        for arm, sets in (j.get("results") or {}).items():
            info = (j.get("arms") or {}).get(arm) or {}
            s = str(info.get("src") or "")
            # 行身份 = adapter 的**路径**，不是臂名：同一个 adapter 在不同 json 里叫
            # ts / sft / adapter.pt 要并成一行；反过来两个不同 adapter 都可能被命名
            # 成 `dpo`，用臂名做键会把它们静默合成一行（踩过）。
            key = s or (arm if arm == "base" else f"{Path(p).stem}:{arm}")
            if key not in label:
                # 同名不同源时补上父目录名，避免表里出现两行都叫 dpo
                clash = [k for k, v in label.items() if v == arm and k != key]
                label[key] = f"{Path(s).parent.name}:{arm}" if (clash and s) else arm
            if s:
                src[key] = s
            dst = readings.setdefault(key, {})
            for st, chans in sets.items():
                if not isinstance(chans, dict):
                    # torch 后端在臂一级写 `_wall_s`（生成总秒）；不是题集，别当读数解析
                    if st.startswith("_"):
                        dst[st] = chans
                    continue
                for ch, rec in chans.items():
                    if isinstance(rec, dict):
                        dst.setdefault(st, {})[ch] = rec
    return readings, src, totals, label


def _cell(readings: dict, arm: str, st: str, totals: dict,
          channel: str = CHANNEL) -> tuple[int, int, int] | None:
    """(ok, total, 截断行数)。截断行数是必需的第二读数：预算内没写完的一题不是「答错」，
    把 12/12 全截断的一格显示成 0/12 会让整张表判一个不存在的地板。"""
    chans = (readings.get(arm) or {}).get(st, {})
    rec = chans.get(channel) if isinstance(chans, dict) else None
    if not rec:
        return None
    tot = rec.get("total") or totals.get(st) or 0
    trunc = int((rec.get("finish") or {}).get("length") or 0)
    return int(rec.get("ok", 0)), int(tot), trunc


def _delta(ok: int, tot: int, base: int | None, trunc: int = 0) -> str:
    if tot and trunc >= tot:
        return f"全未停{tot}"
    s = f"{ok}/{tot}" if base is None else f"{ok}/{tot} ({ok - base:+d})"
    return s if not trunc else f"{s} 未停{trunc}"


_STEP_RE = re.compile(r"^step\s+(\d+):.*?([0-9.]+)\s*ms\s*$", re.M)
_ROWS_RE = re.compile(r"^data:\s*(\d+)\s+items", re.M)
_OBJ_RE = re.compile(r"objective\s+(\w+)", re.M)


def _meta_from_log(log: Path) -> dict:
    """老 run 的兜底：MeZO 在 2026-12-03 之前不写 meta.json，只有 train.log。

    只要 log 里能读到 `step N: … NNN ms`，轮次/训练秒/每步秒就能算出来 ——
    这几列是**效率判据**，不该因为一次归档疏忽就整格留白（留白会被读成「没测」）。
    """
    if not log.is_file():
        return {}
    text = log.read_text(encoding="utf-8", errors="replace")
    steps = _STEP_RE.findall(text)
    meta: dict = {}
    if steps:
        meta["steps_done"] = len(steps)
        meta["train_secs"] = round(sum(float(ms) for _, ms in steps) / 1000.0, 1)
    rows = _ROWS_RE.search(text)
    if rows:
        meta["data_rows"] = int(rows.group(1))
    obj = _OBJ_RE.search(text)
    if obj:
        meta["algo"] = obj.group(1)
    return meta


def _meta_for(src_path: str) -> dict:
    """臂的 meta：训练器写在 `<adapter>.meta.json` 旁边。零阶还有 `<dir>/meta.json` 兜底。"""
    if not src_path:
        return {}
    p = Path(src_path)
    for cand in (p.with_suffix(p.suffix + ".meta.json"), p.parent / "meta.json"):
        if cand.is_file():
            try:
                return json.loads(cand.read_text(encoding="utf-8"))
            except Exception:
                pass
    return _meta_from_log(p.parent / "train.log")


def render(readings: dict, src: dict, totals: dict, as_md: bool,
           label: dict | None = None, channel: str = CHANNEL,
           show_train: bool = False) -> str:
    label = label or {}
    cols = columns_of(readings, show_train) or COLUMNS
    base = {st: _cell(readings, "base", st, totals, channel) for st, _ in cols}
    head = ["训练方式", "算法", "训练数据(行)", "轮次", "训练s", "每步s", "评估s"] + [h for _, h in cols]

    rows: list[list[str]] = []
    # 基准行：base 自己，Δ 列留空
    b0 = ["—（基准）", "base", "—", "—", "—", "—", _eval_secs(readings, "base")]
    for st, _ in cols:
        c = base.get(st)
        b0.append(_delta(c[0], c[1], None, c[2]) if c else "未测")
    rows.append(b0)

    # 同算法同数据可能有多臂（DPO 的 rejected 是否带 EOS 就是两种损失口径），
    # 表里不能出现两行一模一样的「DPO(λ=1)」——用 run 目录名区分。
    tag: dict[str, str] = {}
    seen_algo: dict[str, int] = {}
    for k in readings:
        if k == "base":
            continue
        a = _mode_algo(src.get(k, ""), _meta_for(src.get(k, "")))[1]
        seen_algo[a] = seen_algo.get(a, 0) + 1
    for k in readings:
        if k == "base":
            continue
        meta_k = _meta_for(src.get(k, ""))
        a = _mode_algo(src.get(k, ""), meta_k)[1]
        if seen_algo.get(a, 0) > 1:
            d = Path(src.get(k, "")).parent.name or label.get(k, k)
            tag[k] = f" [{d}]"

    for arm in sorted(readings, key=lambda k: label.get(k, k)):
        if arm == "base":
            continue
        meta = _meta_for(src.get(arm, ""))
        mode, algo = _mode_algo(src.get(arm, ""), meta)
        algo = algo + tag.get(arm, "")
        row = [mode, algo, _data_label(meta), _rounds(meta), _secs(meta), _per_step(meta),
               _eval_secs(readings, arm)]
        for st, _ in cols:
            c = _cell(readings, arm, st, totals, channel)
            if c is None:
                row.append("未测")
            else:
                b = base.get(st)
                row.append(_delta(c[0], c[1], b[0] if b else None, c[2]))
        rows.append(row)

    if as_md:
        out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        out += ["| " + " | ".join(r) + " |" for r in rows]
        return "\n".join(out)
    widths = [max(len(r[i]) for r in [head] + rows) for i in range(len(head))]
    line = "  ".join(h.ljust(w) for h, w in zip(head, widths))
    sep = "  ".join("-" * w for w in widths)
    body = ["  ".join(c.ljust(w) for c, w in zip(r, widths)) for r in rows]
    return "\n".join([line, sep] + body)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="评测 json（glob 也支持）")
    ap.add_argument("--json", action="append", default=[], help="再给一份（可重复）")
    ap.add_argument("--md", action="store_true", help="输出 markdown 表格")
    ap.add_argument("--show-train", action="store_true",
                    help="也显示 train* 列（训练集分数只证明能背，默认不进表）")
    ap.add_argument("--channel", default="auto", choices=("auto", "think_on", "think_off"),
                    help="评测通道；auto = 按哪个通道有数据选（写死会把这批 think_off 的读数"
                         "整表显示成「未测」）")
    a = ap.parse_args()

    paths: list[str] = list(a.json)
    for p in a.paths:
        paths.extend(sorted(glob.glob(p)) or ([p] if Path(p).is_file() else []))
    paths = [p for p in dict.fromkeys(paths) if Path(p).is_file()]
    if not paths:
        raise SystemExit("没有可读的评测 json；先跑 eval.sh / eval_unified.py")

    readings, src, totals, label = _load(paths)
    if "base" not in readings:
        print("注意：这批 json 里没有 base 臂，Δ 无法计算（只显示绝对分）", file=sys.stderr)
    ch, auto = pick_channel(readings, a.channel)
    if auto:
        print(f"通道自动选 {ch}（这批 json 里它才有读数）", file=sys.stderr)
    print(render(readings, src, totals, a.md, label, ch, a.show_train))
    print(f"\n通道 {ch}；Δ 相对同格 base。训练集分数不进表 —— 它只证明能背，不证明学会。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
