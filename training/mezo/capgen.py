"""capgen.py — 一条臂的「生成契约」读数，与 capce.py（teacher-forced CE）互补。

为什么要有它（2026-12-04 定案）：`capce.py` 的三个 CE 读数（mean / tail / eos）在 15 条已知臂上
**都分不开**无害与有害 —— 失败点是两条带护栏训出来的臂 gfl_tol015/025：锚 CE 被压在容差内
（tail +0.046/+0.043，比无害的 tol010 的 +0.057 还低），sud4 仍掉到 1/24、3/24。
侧伤的形态是**生成契约破坏**（不写 `Answer:` 行、到预算不 EOS），teacher-forced 的 CE 看不见它。
所以护栏若要在线拦住侧伤，读的必须是生成，不是 CE。

本工具量四件事（都只看生成，不看 CE）：
  * `ans`   生成里有没有 `Answer:` 行 —— 题面明确要求的收尾格式
  * `stop`  自己吐了 EOS（不是撞预算）
  * `ok`    16 位串命中 gold（真答对；与考场同一判分）
  * `ntok`  平均生成 token 数 —— 侧伤有两个**相反**机制，只有长度分得开：
            撞满预算（不收尾，ntok≈预算）或秒停（立刻 EOS，ntok 极小）。
            2026-12-04 实测：`gfl_tol015` 的 stop 率是全场最高的 4/4，
            但它 4 题只用了 5.0 s（base 214 s）—— 护栏把锚 CE 压住了，模型学会了「秒停」。

用法：
    python capgen.py <锚.jsonl> <arm.npz> [...]
    CAP_ROWS=4 CAP_BUDGET=512 python capgen.py sud4_24.jsonl a.npz b.npz

取行与 `mezo.py: init_cap_guard` / `capce.py` **逐字一致**（等距 `rows[::step][:k]`），
否则离线标定与在线判越界量的不是同一批题。

预算口径（重要）：`CAP_BUDGET` 默认 512，不是考场的 2048。**实测 2048 预算下 4 条锚要
219–313 s/臂**（有害臂全部撞满预算），而零阶一步只有 ~0.3 s —— 一次生成探测 ≈ 1000 步训练，
**步级护栏里放不进去**。生成探测只能用在轮次级（RSI 门控的评测本来就在生成，边际成本为零）。
`ok` 与考场不同口径，别与 eval 的 24 题分数并表。
"""

from __future__ import annotations

import os
import re
import sys
import time
import types
import pathlib as _p

import numpy as np

_TRAIN = _p.Path(__file__).resolve().parents[1]
# 顺序与 mezo.py / capce.py 逐字一致（不能把 common/ 放进 sys.path：common/lora.py 会盖掉
# training/lora.py，而 bind.py 要的是后者的 freeze_all）。
for _d in (_TRAIN / "mezo", _TRAIN, _TRAIN / "backward", _TRAIN / "bench"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

MODEL = "D:/Users/Admin/.cache/modelscope/models/Qwen/Qwen3___5-0___8B"

# 题面要求的收尾行：`Answer: <16 digits>`。允许 markdown 粗体/反引号包裹与多余空白 ——
# 模型写 `**Answer:** 1234…` 同样算履约，格式细节不是契约，**有没有这一行**才是。
# 数字串只需「以数字开头、至少 16 位」，后面跟什么都行：实测 base 写的是
# `**Answer: 34122114312344321**` —— 早期版本要求 16 位后必须跟空白或反引号，
# 于是把履约样本判成「没写 Answer 行」（base ans 0/2，而它明明写了）。
_ANSWER_LINE = re.compile(r"Answer\s*:?\s*\**\s*`?\s*([0-9][0-9 ]{15,60})", re.I)


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    cap_path, arms = sys.argv[1], sys.argv[2:]
    rows = int(os.environ.get("CAP_ROWS", "0") or 0)
    budget = int(os.environ.get("CAP_BUDGET", "512") or 512)

    from bench.torcheng import hf_renderers, TorchEng
    from torch_mezo import apply_npz, bind_model
    from common.data import load_data
    from common import evalgen

    tok, renders = hf_renderers(MODEL)
    render = renders["think_off"]
    args = types.SimpleNamespace(model=MODEL, model_backend="hf", device=None, dtype="bfloat16")
    handle = bind_model(args, log=lambda *a, **k: None)
    handle.freeze()

    z = np.load(arms[0], allow_pickle=True) if arms else None
    rank = int(z["rank"]) if z is not None else 4
    alpha = float(z["alpha"]) if z is not None else 8.0
    handle.inject(targets="auto", rank=rank, alpha=alpha, seed=0)
    eng = TorchEng(handle, tok, max_context=6144, log=lambda *a, **k: None)

    pairs = load_data(cap_path, "")
    n_all = len(pairs)
    pick = None
    if rows:
        step = max(1, n_all // rows)
        pick = list(range(0, n_all, step))[:rows]
        pairs = [pairs[i] for i in pick]
    enc = [tok.encode(render(q), parse_special=True) for q, _ in pairs]
    golds = [str(a).strip() for _, a in pairs]
    print(f"锚集: {cap_path}（{n_all} 条里取 {len(pairs)} 条"
          + (f"，行下标 {pick}" if pick else "，全用")
          + f"），预算 {budget} token  rank {rank} alpha {alpha:g}", flush=True)

    def probe() -> tuple[int, int, int, float, float]:
        """→ (有 Answer: 行, stop, 命中 gold, 平均生成 token, 墙钟秒)。"""
        t0 = time.time()
        n_ans = n_stop = n_ok = n_tok = 0
        for ids, gold in zip(enc, golds):
            gen, _ms = eng.gen(ids, budget)
            fin = str(getattr(eng, "last_finish", "") or "")
            txt = tok.decode(gen)
            n_tok += len(gen)
            if fin == "stop":
                n_stop += 1
            m = _ANSWER_LINE.search(txt)
            if m:
                n_ans += 1
                digits = re.sub(r"[^0-9]", "", m.group(1))
                if gold and gold in digits:
                    n_ok += 1
        return n_ans, n_stop, n_ok, n_tok / max(1, len(enc)), time.time() - t0

    n = len(enc)
    a0, s0, o0, t0_, w0 = probe()
    print(f"{'base':<24s} ans {a0}/{n}  stop {s0}/{n}  ok {o0}/{n}  "
          f"ntok {t0_:.0f}  （{w0:.1f} s）", flush=True)
    for path in arms:
        info = apply_npz(handle.model, path, strict=False)
        a, s, o, tk, w = probe()
        d = f"ans {a - a0:+d}  stop {s - s0:+d}  ok {o - o0:+d}"
        print(f"{_p.Path(path).parent.name:<24s} ans {a}/{n}  stop {s}/{n}  ok {o}/{n}  "
              f"ntok {tk:.0f}  Δ {d}  （{w:.1f} s，{info['restored']} 个挂点）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
