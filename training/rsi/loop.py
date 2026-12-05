#!/usr/bin/env python3
"""RSI 闭环驱动：采样 → 验证 → 建数据 → 训练 → 统一考场 → 门控 → 下一轮。

    python training/rsi/loop.py --rounds 2 \
        --model D:/.../Qwen3___5-0___8B \
        --prompts set:train21_v2 \
        --target-sets id20 --retention-sets sud4_24 \
        --trainer mezo --train-extra "--steps 400 --zo-step-max-rel 1.06e-2 --cap-read tail" \
        --k 4 --max-new 512 --temperature 0.9 \
        --out .workbuddy/tmp/rsi/run1

每一轮做的事（全部走项目已有的训练/评测入口，本文件只做编排与门控）：

1. **采样**：用上一轮**被接受**的 θ（第一轮 = 基座）按 temperature 采 K 条/题
   （`rsi/sample.py`），判分器与考场同一个（`common/evalgen.score`）。
2. **建数据**（`rsi/build.py`）：SFT 只收验证过且没进复读环的；DPO 收同题一好一坏；
   GRPO 收连续 `group-size` 行同 prompt。
3. **训练**：调 `mezo.py`（零阶）或 `backward/sft.py`（反传），`--init-adapter` 接上一轮
   被接受的产物 —— **这就是「模型用项目提供的训练方法自我训练」的那一步**。
4. **评测**：`eval_unified.py` 在同一次运行里评 base 与候选（同进程、同 decode 协议）。
5. **门控**（`rsi/build.gate_round`）：有效性不许退、保持集与契约锚在 base。拒绝就把
   权重留在上一轮，下一轮照旧从它采样。

## 已知的口径边界（照抄结论，不重复踩）

* 采样是 temperature、考场是贪心 —— **两套 decode 协议**，采样命中率只用来筛数据。
* 训练数据用 `--think-targets raw` **原样回灌**（含思考段）：压缩式答案会掉能力
  （0.8B 短中文断言把 sud4 打到 2/24），自己生成的轨迹天然与基座同风格。
* 保持集要带长预算档（16384）。2048 档四臂全 11/12 一点没掉，16384 才崩。
* 引擎后端（35B）本文件不直接支持：采样要 `collect_rollouts.py`（HTTP，不占训练显存），
  训练与评测各自起引擎。做法见 `training/rsi/README` 段的说明 —— 未在本轮验证。
* **不要为了快而覆盖评测预算**（`--eval-extra "--max-new …"`）：2026-12-04 冒烟里把预算压到
  256 后，base 的 `sud4_24` 直接掉到 0/24 —— 保持集变成地板，护栏就什么也量不出来。
  判据必须先校准（`eval_unified.py --calibrate`：base 的 p=ok/total 要落在 0.5 附近）。
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

_TRAIN = Path(__file__).resolve().parents[1]
_REPO = _TRAIN.parent
for _d in (_TRAIN / "mezo", _TRAIN, _TRAIN / "backward", _TRAIN / "bench"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from rsi.build import build_round, gate_round, render_report  # noqa: E402


def _run(cmd: list[str], log_path: Path) -> float:
    """跑一条子进程并把输出落到 log，返回墙钟秒。"""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(_REPO))
    wall = time.time() - t0
    if p.returncode != 0:
        raise SystemExit(f"子进程失败（{p.returncode}）：{' '.join(cmd)}\n日志：{log_path}")
    return wall


def _read_eval(path: Path, channel: str) -> dict:
    """eval_unified 的 JSON → `{"target": {...}, "retention": {...}}` 形状（arm 名原样保留）。"""
    d = json.loads(path.read_text(encoding="utf-8"))
    return d.get("results", {})


def _arm_records(results: dict, arm: str, sets: list[str], channel: str) -> dict:
    out = {}
    for st in sets:
        rec = ((results.get(arm) or {}).get(st) or {}).get(channel)
        if rec:
            out[st] = rec
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="RSI 闭环：采样→验证→训练→考场→门控")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--model", required=True, help="HF 权重目录（torch 后端）")
    ap.add_argument("--prompts", required=True, help="set:<题集名> 或 jsonl:<路径>（{prompt,answer}）")
    ap.add_argument("--target-sets", default="id20", help="有效性判据题集（逗号分隔）")
    ap.add_argument("--retention-sets", default="sud4_24", help="保持集（逗号分隔；建议带 16384 档）")
    ap.add_argument("--channel", default="think_off", choices=("think_off", "think_on"),
                    help="采样/训练/评测都用同一条通道（跨通道读数不可比）")
    ap.add_argument("--trainer", default="mezo", choices=("mezo", "sft"),
                    help="mezo=零阶（mezo.py），sft=反传（backward/sft.py）")
    ap.add_argument("--train-extra", default="", help="透传给训练器的其余参数（一条字符串）")
    ap.add_argument("--k", type=int, default=4, help="每题采样条数")
    ap.add_argument("--prompt-limit", type=int, default=0,
                    help="只采前 N 道题（0=全部）。冒烟与小轮次用；注意别把判据题集当采样源")
    ap.add_argument("--max-new", type=int, default=512, help="采样预算")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--group-size", type=int, default=4, help="GRPO 组大小（= --k 时最自然）")
    ap.add_argument("--retention-drop", type=int, default=1)
    ap.add_argument("--stop-drop", type=float, default=0.10)
    ap.add_argument("--degen-tol", type=int, default=0)
    ap.add_argument("--ans-drop", type=int, default=1,
                    help="契约判据：写 `Answer:` 行的条数允许比 base 少几条（默认 1）。"
                         "侧伤形态是输出契约破坏（不写收尾行、提前 EOS），`ok` 掉分分不清"
                         "「算错」与「不收尾」，单列一条才判得清。仅对带 answer_line 读数的"
                         "题集（数独）生效")
    ap.add_argument("--min-gain", type=int, default=1,
                    help="相对 base 的最小净增（默认 1）。**默认必须 ≥1**：一轮下来目标集没比 base 好，"
                         "就等于白位移 —— 接受它会让下一轮从一个没理由的位移上继续采。"
                         "2026-12-04 冒烟实测：min_gain=0 时「id20 0/20 = base 0/20」的空转轮也被接受。"
                         "要允许「不退步即接受」显式给 0")
    ap.add_argument("--eval-extra", default="", help="透传给 eval_unified 的其余参数")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    targets = [s.strip() for s in a.target_sets.split(",") if s.strip()]
    retents = [s.strip() for s in a.retention_sets.split(",") if s.strip()]
    py = sys.executable
    rounds: list[dict] = []
    accepted_adapter = ""            # 上一轮被接受的产物；"" = 基座
    prev_records: dict | None = None

    for r in range(1, int(a.rounds) + 1):
        rd = out / f"round{r}"
        rd.mkdir(parents=True, exist_ok=True)
        print(f"\n===== RSI 第 {r}/{a.rounds} 轮（起点 "
              f"{Path(accepted_adapter).name if accepted_adapter else 'base'}）=====", flush=True)

        # ① 采样（用被接受的 θ）
        from rsi.sample import load_prompts, sample_round
        prompts = load_prompts(a.prompts)
        if a.prompt_limit:
            prompts = prompts[:int(a.prompt_limit)]
        t0 = time.time()
        sres = sample_round(a.model, prompts, k=a.k, max_new=a.max_new,
                            temperature=a.temperature, top_p=a.top_p, channel=a.channel,
                            adapter=accepted_adapter, seed=a.seed, round_=r)
        sample_s = time.time() - t0
        (rd / "samples.jsonl").write_text(
            "\n".join(json.dumps(s, ensure_ascii=False) for s in sres["samples"]) + "\n",
            encoding="utf-8")
        (rd / "sample_stats.json").write_text(json.dumps(sres["stats"], ensure_ascii=False, indent=1),
                                              encoding="utf-8")
        built = build_round(sres["samples"], rd, group_size=a.group_size)
        print(f"  采样 {built['n_samples']} 条 / 命中 {built['n_hit']} / "
              f"{built['n_prompts_hit']}/{built['n_prompts']} 题有正样本；"
              f"sft {built['counts']['sft']} · dpo {built['counts']['dpo']} · "
              f"rollouts {built['counts']['rollouts']}；{sample_s:.0f}s", flush=True)
        if not built["counts"]["sft"]:
            print("  ** 这一轮一条正样本都没有：不训练，门控直接拒绝（RSI 的正常失败形态之一）",
                  flush=True)
            gate = {"accept": False, "reasons": ["本轮没有验证过的采样，无数据可训"], "metrics": {}}
            rounds.append({"round": r, "sample": built | {"n_samples": built["n_samples"]},
                           "trainer": a.trainer, "train_s": 0.0, "eval_s": 0.0, "gate": gate,
                           "adapter": accepted_adapter})
            (out / "rounds.json").write_text(json.dumps(rounds, ensure_ascii=False, indent=1),
                                             encoding="utf-8")
            continue

        # ② 训练（走项目自己的训练入口）
        data = built["paths"]["sft"]
        cand = rd / ("adapter.npz" if a.trainer == "mezo" else "adapter.pt")
        if a.trainer == "mezo":
            cmd = [py, str(_TRAIN / "mezo" / "mezo.py"), "--model", a.model,
                   "--data", f"jsonl:{data}", "--think-targets", "raw",
                   "--out", str(cand), "--work", str(rd / "work"),
                   "--metrics", str(rd / "metrics.jsonl"), "--seed", str(a.seed)]
        else:
            cmd = [py, str(_TRAIN / "backward" / "sft.py"), "--model", a.model,
                   "--data", f"jsonl:{data}", "--think-channels", "raw",
                   "--out", str(cand), "--seed", str(a.seed)]
        if accepted_adapter:
            cmd += ["--init-adapter", accepted_adapter]
        cmd += shlex.split(a.train_extra)
        train_s = _run(cmd, rd / "train.log")
        if not cand.exists():
            raise SystemExit(f"训练没产出 {cand}（看 {rd / 'train.log'}）")
        print(f"  训练 {a.trainer} {train_s:.0f}s → {cand.name}", flush=True)

        # ③ 评测（base 与候选同进程）
        ev = rd / "eval.json"
        cmd = [py, str(_TRAIN / "eval_unified.py"), "--backend", "torch", "--model", a.model,
               "--arms", f"cand={cand}", "--sets", ",".join(targets + retents),
               "--channels", a.channel, "--out", str(ev)]
        cmd += shlex.split(a.eval_extra)
        eval_s = _run(cmd, rd / "eval.log")
        results = _read_eval(ev, a.channel)
        cur = {"target": _arm_records(results, "cand", targets, a.channel),
               "retention": _arm_records(results, "cand", retents, a.channel)}
        base = {"target": _arm_records(results, "base", targets, a.channel),
                "retention": _arm_records(results, "base", retents, a.channel)}
        gate = gate_round(cur, prev_records, base, retention_drop=a.retention_drop,
                          stop_drop=a.stop_drop, degen_tol=a.degen_tol, min_gain=a.min_gain,
                          ans_drop=a.ans_drop)
        print(f"  评测 {eval_s:.0f}s；门控 {'✅ 接受' if gate['accept'] else '❌ 拒绝'}", flush=True)
        for why in gate["reasons"]:
            print(f"    - {why}", flush=True)

        rounds.append({"round": r, "sample": {"n_samples": built["n_samples"],
                                              "n_hit": built["n_hit"],
                                              "n_prompts": built["n_prompts"]},
                       "trainer": a.trainer, "train_s": round(train_s, 1),
                       "eval_s": round(eval_s, 1), "gate": gate, "adapter": str(cand),
                       "sample_stats": sres["stats"]})
        (out / "rounds.json").write_text(json.dumps(rounds, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
        if gate["accept"]:
            accepted_adapter = str(cand)
            prev_records = cur
        else:
            print("  权重留在上一轮；下一轮照旧从它采样", flush=True)

    (out / "report.md").write_text(
        "# RSI 闭环报告\n\n"
        f"- 模型：`{a.model}`\n- 通道：{a.channel}（采样/训练/评测同一条）\n"
        f"- 采样：k={a.k} temperature={a.temperature} top_p={a.top_p} max_new={a.max_new}"
        f"（**与考场的贪心是两套 decode 协议**）\n"
        f"- 训练器：{a.trainer} `{a.train_extra}`\n\n" + render_report(rounds) + "\n",
        encoding="utf-8")
    print("\n" + render_report(rounds), flush=True)
    print(f"\n报告：{out / 'report.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
