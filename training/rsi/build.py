"""RSI 轮次的数据构建与准入门（**纯逻辑**：不 import torch、不起子进程，可直接测）。

RSI（递归自我改进）一圈的形状：

    采样(当前被接受的 θ) → 验证(与考场同一个判分器) → 建数据 → 训练 → 统一考场
      → 门控(有效 / 无害 / 契约) → 接受则下一轮从新 θ 继续，拒绝则原地不动

这个模块只管两件不需要 GPU 的事：

1. **建数据**（`build_round`）：把采样记录按「验证过 / 没验证过」拆成三种训练文件 ——
   SFT 只吃验证过的，DPO 要同题的一好一坏，GRPO 要连续 `--group-size` 行同 prompt。
2. **门控**（`gate_round`）：一轮训完到底留不留新权重。

## 门控为什么这么定（全部来自 2026-12-03 / 12-04 的实测）

* **保持集与契约锚在 base，不锚在上一轮**。逐轮只跟上一轮比，会让「每轮掉 1 条」永远
  合规 —— 那正是要挡的形状。base 每轮都在同一次 `eval_unified` 里重测（同进程、同
  decode 协议），所以这条锚没有跨进程噪声。
* **有效性跟上一轮比**（不许退），并且要求相对 base 有 `--min-gain` 的净增（默认 0，
  即「不比 base 差」）。有效性的判据是生成 `ok`，不是 logp —— logp/CE 学得会、生成崩的
  臂见过太多（0.8B `aim_small_cap06`：斜率最高、id20 0/20）。
* **契约**（`stop` 率 / 复读环条数）单列一条。侧伤的可观测形态是「不再按题面格式收尾」
  与「到预算还不 EOS」，而 CE 平均量不出来（整行平均只涨 +0.246 就让 sud4 6/24 → 0/24）。
* **长预算保持集必须带**（16384 档）。损伤只在长程预算下暴露：`math_mid12`（2048）四臂
  全 11/12 一点没掉，`math_aime12`（16384）才崩，失败形态全是 `loop`/`length`。

## 采样口径提醒

采样用 temperature（`sample.py`），考场用贪心 —— **这是两套 decode 协议**，采样出来的
`ok` 率只能用来「筛数据」，不能与考场读数并表。筛完的数据是否真的有用，只由门控里的
贪心考场读数说了算。
"""

from __future__ import annotations

import json
from pathlib import Path


# ---------------------------------------------------------------- 记录形状
def sample_record(prompt: str, answer: str, text: str, *, hit: bool, clean: bool,
                  finish: str, degenerate: bool, content: str = "", think: str = "",
                  round_: int = 0, idx: int = 0, train_text: str = "") -> dict:
    """一条采样记录的规范形状（采样器与门控共用）。

    `text` 是判分用的原始解码（与考场同口径，保留特殊符号）；`train_text` 是回灌用的干净
    文本（`skip_special_tokens=True`）。缺省时回灌用 `text`。
    """
    return {"prompt": prompt, "answer": answer, "text": text, "content": content,
            "think": think, "hit": bool(hit), "clean": bool(clean), "finish": finish,
            "degenerate": bool(degenerate), "round": int(round_), "idx": int(idx),
            "train_text": train_text or text}


def _train_text(s: dict) -> str:
    """回灌用文本：优先 `train_text`（已剥特殊符号），否则退回 `text`。"""
    return s.get("train_text") or s["text"]


def split_samples(samples: list[dict]) -> tuple[list[dict], list[dict]]:
    """→ (验证过的, 没验证过的)。**只收 `hit` 且没进复读环的**当正样本。

    复读环即使「命中」也不要：子串判据会把「我是 X；我是 X；…」算成答对
    （2026-11-26 统一重评实测），把它喂回训练等于教模型复读。
    """
    good = [s for s in samples if s.get("hit") and not s.get("degenerate")]
    bad = [s for s in samples if not s.get("hit") or s.get("degenerate")]
    return good, bad


def _write_jsonl(path: Path, rows: list[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def build_round(samples: list[dict], out_dir: Path, *, group_size: int = 4,
                max_sft: int = 0, dedup: bool = True) -> dict:
    """把一轮采样写成三种训练文件，返回各文件的行数与路径。

    * `sft.jsonl`      {prompt, answer} —— answer 是**模型自己生成的那段全文**（含思考段，
      训练时配 `--think-targets raw` 原样回灌）。刻意不改写、不压缩：答案形态决定侧伤
      （0.8B 上短中文断言把 sud4 打到 2/24，长答案/英文都保住），而自己生成的轨迹天然
      与基座同风格 —— 这正是「重放只能用与基座同风格的长推理当锚」那条结论。
    * `dpo.jsonl`      {prompt, chosen, rejected} —— 只收**同题**一好一坏。
    * `rollouts.jsonl` {prompt, completion, reward} —— 连续 `group_size` 行同 prompt，
      reward = 命中 1.0 / 否则 0.0（GRPO 的组内优势）。

    `dedup`：同一 prompt 的多条命中只留第一条（否则一个简单题会被重复喂 K 次，
    分布被少数题 dominating）。`max_sft>0` 再截断行数。
    """
    good, bad = split_samples(samples)
    by_prompt_good: dict[str, list[dict]] = {}
    for s in good:
        by_prompt_good.setdefault(s["prompt"], []).append(s)
    by_prompt_bad: dict[str, list[dict]] = {}
    for s in bad:
        by_prompt_bad.setdefault(s["prompt"], []).append(s)

    sft_rows = []
    for p, ss in by_prompt_good.items():
        pick = ss[:1] if dedup else ss
        for s in pick:
            sft_rows.append({"prompt": p, "answer": _train_text(s)})
    if max_sft and len(sft_rows) > max_sft:
        sft_rows = sft_rows[:max_sft]

    dpo_rows = []
    for p, ss in by_prompt_good.items():
        if p in by_prompt_bad:
            dpo_rows.append({"prompt": p, "chosen": _train_text(ss[0]),
                             "rejected": _train_text(by_prompt_bad[p][0])})

    roll_rows = []
    for p in list(by_prompt_good) + [x for x in by_prompt_bad if x not in by_prompt_good]:
        grp = (by_prompt_good.get(p, []) + by_prompt_bad.get(p, []))[:group_size]
        if len(grp) < 2:
            continue                       # 组内只剩一条 ⇒ 没有优势可比，不写
        for s in grp:
            roll_rows.append({"prompt": p, "completion": _train_text(s),
                              "reward": 1.0 if (s.get("hit") and not s.get("degenerate")) else 0.0})

    out_dir.mkdir(parents=True, exist_ok=True)
    n = {
        "sft": _write_jsonl(out_dir / "sft.jsonl", sft_rows),
        "dpo": _write_jsonl(out_dir / "dpo.jsonl", dpo_rows),
        "rollouts": _write_jsonl(out_dir / "rollouts.jsonl", roll_rows),
    }
    return {
        "counts": n,
        "paths": {k: str(out_dir / f"{k}.jsonl") for k in n},
        "n_samples": len(samples),
        "n_hit": len(good),
        "n_prompts": len({s["prompt"] for s in samples}),
        "n_prompts_hit": len(by_prompt_good),
    }


# ---------------------------------------------------------------- 门控
def _stop_rate(rec: dict) -> float | None:
    fin = rec.get("finish") or {}
    tot = int(rec.get("total") or 0)
    if not fin or not tot:
        return None
    return float(fin.get("stop", 0)) / tot


def _answer_line(rec: dict) -> int | None:
    """写了题面要求的收尾行（`Answer: <digits>`）的条数；题集没这个读数时返回 None。

    为什么单列一条判据（2026-12-04）：侧伤的形态是**输出契约破坏** —— 不写 `Answer:` 行、
    提前 EOS、写成 `### Step 1:` 就停 —— 而不是算错。`ok` 掉分时它分不清这两种；
    stop 率也分不清（撞预算前刚好吐 EOS 仍算 stop）。
    数独这类题集现在在 `evalgen.eval_sudoku` 里带 `answer_line` 计数。
    """
    v = rec.get("answer_line")
    return None if v is None else int(v)


def gate_round(cur: dict, prev: dict | None, base: dict, *, retention_drop: int = 1,
               stop_drop: float = 0.10, degen_tol: int = 0, min_gain: int = 0,
               ans_drop: int = 1) -> dict:
    """一轮的门控。`cur` / `prev` / `base` 形状：

        {"target": {题集名: rec}, "retention": {题集名: rec}}

    `rec` 是 `evalgen.record()` / `eval_sudoku()` 的形状
    （`ok` / `total` / `finish` / `degenerate` / 可选 `answer_line`）。
    `base` 必须是**同一次评测里**的 base 臂（同进程、同 decode 协议）。

    返回 `{"accept": bool, "reasons": [str], "metrics": {...}}`；`reasons` 逐条写清
    是哪一条判据、差多少 —— 拒绝时必须能直接回答「为什么不是这条臂」。
    """
    reasons: list[str] = []
    metrics: dict = {}

    def ok(rec):
        return int(rec.get("ok") or 0)

    # ① 有效性：不许比上一轮退，且相对 base 有净增（min_gain 默认 0 = 不比 base 差）
    t_cur = cur.get("target", {})
    t_prev = (prev or {}).get("target", {})
    t_base = base.get("target", {})
    for name, rec in t_cur.items():
        c, p, b = ok(rec), ok(t_prev.get(name, {})) if t_prev else None, ok(t_base.get(name, {}))
        tot = int(rec.get("total") or 0)
        metrics[f"target/{name}"] = {"cur": c, "prev": p, "base": b, "total": tot}
        if p is not None and c < p:
            reasons.append(f"有效性回退：{name} {p} → {c}（上一轮更高）")
        if name in t_base and c < b + min_gain:
            reasons.append(f"有效性不足：{name} {c} < base {b} + min_gain {min_gain}")

    # ② 保持：锚在 **base**（防逐轮慢漂），每套允许掉 retention_drop 条
    r_cur = cur.get("retention", {})
    r_base = base.get("retention", {})
    for name, rec in r_cur.items():
        if name not in r_base:
            continue
        c, b = ok(rec), ok(r_base[name])
        tot = int(rec.get("total") or 0)
        metrics[f"retention/{name}"] = {"cur": c, "base": b, "total": tot}
        if c < b - retention_drop:
            reasons.append(f"保持集掉分：{name} base {b} → {c}（允许掉 {retention_drop}）")

    # ③ 契约：收尾行、stop 率与复读环条数（侧伤的可观测形态，CE 平均量不出来）
    for group in ("target", "retention"):
        for name, rec in (cur.get(group) or {}).items():
            brec = (base.get(group) or {}).get(name)
            if not brec:
                continue
            ca, ba = _answer_line(rec), _answer_line(brec)
            if ca is not None and ba is not None:
                metrics[f"answer_line/{group}/{name}"] = {"cur": ca, "base": ba}
                if ca < ba - ans_drop:
                    reasons.append(f"契约退化：{group}/{name} 写 `Answer:` 行的条数 "
                                   f"{ba} → {ca}（允许掉 {ans_drop}）")
            cs, bs = _stop_rate(rec), _stop_rate(brec)
            if cs is not None and bs is not None:
                metrics[f"stop/{group}/{name}"] = {"cur": cs, "base": bs}
                if cs < bs - stop_drop:
                    reasons.append(f"契约退化：{group}/{name} stop 率 {bs:.0%} → {cs:.0%}"
                                   f"（允许掉 {stop_drop:.0%}）")
            cd = int(rec.get("degenerate") or 0)
            bd = int(brec.get("degenerate") or 0)
            if cd > bd + degen_tol:
                reasons.append(f"复读环增加：{group}/{name} {bd} → {cd} 条（容差 {degen_tol}）")

    return {"accept": not reasons, "reasons": reasons, "metrics": metrics}


def render_report(rounds: list[dict]) -> str:
    """把各轮结果渲染成一张 markdown 表（口径列必须带：后端 / 通道 / 采样温度）。"""
    lines = ["| 轮 | 采样命中率 | 训练 | 训练s | 评估s | 目标集 ok | 保持集 ok | 契约 stop | 契约 Answer: | 门控 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rounds:
        g = r.get("gate", {})
        m = g.get("metrics", {})
        tgt = "/".join(f"{v['cur']}/{v['total']}" for k, v in m.items() if k.startswith("target/"))
        ret = "/".join(f"{v['cur']}/{v['total']}" for k, v in m.items() if k.startswith("retention/"))
        stp = "/".join(f"{v['cur']:.0%}" for k, v in m.items() if k.startswith("stop/"))
        ans = "/".join(f"{v['cur']}←{v['base']}" for k, v in m.items() if k.startswith("answer_line/"))
        s = r.get("sample", {})
        hit = f"{s.get('n_hit', 0)}/{s.get('n_samples', 0)}"
        lines.append(f"| {r.get('round')} | {hit} | {r.get('trainer', '')} | "
                     f"{r.get('train_s', 0):.0f} | {r.get('eval_s', 0):.0f} | {tgt} | {ret} | "
                     f"{stp} | {ans or '—'} | "
                     f"{'✅ 接受' if g.get('accept') else '❌ ' + '；'.join(g.get('reasons', []))} |")
    return "\n".join(lines)
