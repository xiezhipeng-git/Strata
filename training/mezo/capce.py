"""capce.py — 一条臂的「能力 CE」读数（锚集上的 nats/token），与训练里的护栏同一把尺子。

为什么单独有它：护栏每步读的那个数必须能**在事后被独立复算**，否则「护栏说没伤」只是一句
自证。这里用与训练完全相同的一条路径（同一模型、同一 inject、同一 render、同一 answer 段
切片）在任意 npz 上复算，于是三件事可以对着看：
  * θ₀ 的锚 CE（起点）
  * 训练中护栏日志里的读数
  * 训完之后独立复算的锚 CE

用法：
    python capce.py <锚.jsonl> <arm.npz> [...]

口径与评测不同，别混：这是 **teacher-forced CE**（沿给定答案算概率），不是生成通过率。
两者会分叉（CE 平、生成塌）—— 所以最终表格里两列都要有。
"""

from __future__ import annotations

import sys
import types
import pathlib as _p

import numpy as np

_TRAIN = _p.Path(__file__).resolve().parents[1]
# 顺序与 mezo.py 逐字一致：先 mezo、再 training、再 backward、再 bench（每次插到最前，
# 所以实际搜索序是 bench → backward → training → mezo）。
# **不能把 common/ 放进 sys.path**：common/lora.py 会盖掉 training/lora.py，
# 而 bind.py 要的是后者的 `freeze_all`（2026-12-03 踩过：AttributeError）。
for _d in (_TRAIN / "mezo", _TRAIN, _TRAIN / "backward", _TRAIN / "bench"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

MODEL = "D:/Users/Admin/.cache/modelscope/models/Qwen/Qwen3___5-0___8B"


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    cap_path, arms = sys.argv[1], sys.argv[2:]
    import os
    rows = int(os.environ.get("CAP_ROWS", "0") or 0)
    # 取行必须与 `mezo.py: init_cap_guard` **逐字一致**：那边是等距抽 `rows[::step][:k]`
    # （step = len // k），不是取前 k 条。2026-12-04 踩过：这里原来写 `pairs[:rows]`，
    # 于是「离线标 tol」与「在线判越界」量的不是同一批 token —— 24 行取 4 条时两边分别是
    # 第 0/1/2/3 行与第 0/6/12/18 行，阈值 0.10 标在错的尺子上。
    # 锚集变长时等距取行还能覆盖整份锚的分布，取前 k 条只覆盖开头。
    pick = None

    from bench.torcheng import hf_renderers
    from torch_mezo import apply_npz, bind_model, TorchMezoEng
    from common.data import load_data
    from common.encode import enc_answer, eos_id

    tok, renders = hf_renderers(MODEL)
    render = renders["think_off"]
    eos = eos_id(tok)

    args = types.SimpleNamespace(model=MODEL, model_backend="hf", device=None, dtype="bfloat16")
    handle = bind_model(args, log=lambda *a, **k: None)
    handle.freeze()

    # 臂的 rank/alpha 从 npz 读（alpha 猜错等于换一条缩放）
    z = np.load(arms[0], allow_pickle=True) if arms else None
    rank = int(z["rank"]) if z is not None else 4
    alpha = float(z["alpha"]) if z is not None else 8.0
    handle.inject(targets="auto", rank=rank, alpha=alpha, seed=0)

    eng = TorchMezoEng(handle, tok, alpha=alpha)
    pairs = load_data(cap_path, "")
    n_all = len(pairs)
    if rows:
        step = max(1, n_all // rows)
        pick = list(range(0, n_all, step))[:rows]
        pairs = [pairs[i] for i in pick]
    items = []
    for q, a in pairs:
        seq, plen = enc_answer(tok, render, q, a, eos=eos)
        items.append({"seq": seq, "start": plen})
    print(f"锚集: {cap_path}（{n_all} 条里取 {len(items)} 条"
          + (f"，行下标 {pick}" if pick else "，全用")
          + f"，{sum(len(i['seq']) - i['start'] for i in items)} 个监督 token）"
          f"  rank {rank} alpha {alpha:g}", flush=True)

    def ce_of() -> tuple[float, float, float, float]:
        """返回 `(全段 CE, 末 8 token CE, EOS 概率, EOS logp)`。

        为什么不止一个数（2026-12-03 定案，容差阶梯实测）：
          整行平均 CE 在 fl_nog 上只涨 +0.246，而 sud4 从 6/24 掉到 0/24 ——
          平均把「少数 token 上的大变化」摊平了，所以它既不敏感、也选不出护栏的容差。
          侧伤的具体形态是「不写 Answer:、到预算还不 EOS」（length 21–23/24），
          所以真正要盯的是**答案尾部**和**EOS 概率**，不是全行平均。
        """
        total, ntok = 0.0, 0
        tail, ntail = 0.0, 0
        eos_lp = []
        for it in items:
            slp, _ = eng.score(it["seq"])
            seg = slp[it["start"] - 1:]
            total += -float(np.sum(seg))
            ntok += int(seg.size)
            k = min(8, seg.size)
            tail += -float(np.sum(seg[-k:]))
            ntail += int(k)
            eos_lp.append(float(seg[-1]))          # 末 token 就是 EOS：它的 logp 直接反映「会不会停」
        return total / ntok, tail / ntail, float(np.mean(np.exp(eos_lp))), float(np.mean(eos_lp))

    head = ("cap-CE", "tail-CE", "p(EOS)")
    base = ce_of()
    print(f"{'base':<24s} " + "  ".join(f"{h} {v:.4f}" for h, v in zip(head, base)) +
          f"  （{len(items)} 条锚）", flush=True)
    for path in arms:
        info = apply_npz(handle.model, path, strict=False)
        cur = ce_of()
        d = "  ".join(f"{h} {c - b:+.4f}" for h, c, b in zip(head, cur, base))
        print(f"{_p.Path(path).parent.name:<24s} " +
              "  ".join(f"{h} {v:.4f}" for h, v in zip(head, cur)) +
              f"  Δ {d}  （{info['restored']} 个挂点，缺 {len(info['missing'])}）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
