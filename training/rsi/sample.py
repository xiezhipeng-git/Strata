"""RSI 采样器（torch 后端）：用**当前被接受的 θ** 采 K 条/题，再用考场同一个判分器验证。

为什么单独写一个采样器，而不复用 `bench/torcheng.TorchEng`：
`TorchEng` 的契约是**贪心 + 逐位可复现**（考场的读数靠它）。RSI 采样要的是多样性
（temperature），那是**另一套 decode 协议** —— 与「批生成是另一个协议，不与单条口径并表」
同性质。所以这里自己调 `generate(do_sample=True)`，并且在记录里写明 `temperature`/`top_p`，
采样出来的命中率只能用来**筛数据**，不能进考场表。

验证用 `common/evalgen.score`（与考场同一个判分器）：「训练数据是对的」与「考场算对」
是同一个定义，否则 RSI 会把判分口径的差当成能力增量。

引擎后端（35B）不走这里：采样用 `collect_rollouts.py`（HTTP，不占训练显存），
再把它的 `{prompt, completion}` 交给 `build.build_round` 走同一套筛选与门控。
"""

from __future__ import annotations

import sys
import time
import types
from pathlib import Path

_TRAIN = Path(__file__).resolve().parents[1]
# 顺序与 mezo.py / capce.py 逐字一致：bench → backward → training → mezo（每次插到最前）。
# **不能把 common/ 放进 sys.path**：common/lora.py 会盖掉 training/lora.py。
for _d in (_TRAIN / "mezo", _TRAIN, _TRAIN / "backward", _TRAIN / "bench"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from rsi.build import sample_record  # noqa: E402


def load_prompts(spec: str) -> list[dict]:
    """`set:<名字>`（evalgen 登记的题集）或 `jsonl:<路径>` / 裸路径 → [{prompt, answer}]。

    只认 `hit` 型题集：判分器是子串/答案匹配。`sudoku` 型（`evalgen.eval_sudoku` 走另一套
    合法性判分）不在这里支持 —— 要做数独 RSI 得先把那套判分接成逐条接口。
    """
    from common import evalgen

    s = (spec or "").strip()
    if s.startswith("set:"):
        rows, meta = evalgen.load_set(s[4:])
        if meta.get("kind") not in (None, "hit"):
            raise SystemExit(f"{s}：判分类型 {meta.get('kind')!r} 不支持（只认 hit 型）")
        return [{"prompt": r["prompt"], "answer": r["answer"]} for r in rows]
    path = s[len("jsonl:"):] if s.startswith("jsonl:") else s
    import json
    out = []
    for ln, line in enumerate(open(path, encoding="utf-8"), 1):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if "prompt" not in r or "answer" not in r:
            raise SystemExit(f"{path}:{ln}: 需要 prompt 与 answer 两个字段")
        out.append({"prompt": r["prompt"], "answer": r["answer"]})
    return out


def sample_round(model_dir: str, prompts: list[dict], *, k: int = 4, max_new: int = 512,
                 temperature: float = 0.9, top_p: float = 0.95, channel: str = "think_off",
                 adapter: str = "", device: str | None = None, dtype: str = "bfloat16",
                 seed: int = 0, max_context: int = 0, round_: int = 0, log=print) -> dict:
    """采一轮。返回 `{"samples": [...], "stats": {...}}`。

    `adapter`：空 = 基座；给了就把 npz 装上（rank/alpha 从 npz 读 —— alpha 猜错等于换一条
    缩放，2026-12-03 踩过：MeZO 训的是 alpha 8，评测按 32 注入 ⇒ 读数整体失真）。
    """
    import numpy as np
    import torch
    from bench.torcheng import hf_renderers
    from common import evalgen
    from torch_mezo import apply_npz, bind_model

    tok, renders = hf_renderers(model_dir)
    render = renders[channel]
    args = types.SimpleNamespace(model=model_dir, model_backend="hf", device=device, dtype=dtype)
    handle = bind_model(args, log=log)
    handle.freeze()
    if adapter:
        z = np.load(adapter, allow_pickle=True)
        rank = int(z["rank"]) if "rank" in z.files else 4
        alpha = float(z["alpha"]) if "alpha" in z.files else 8.0
        handle.inject(targets="auto", rank=rank, alpha=alpha, seed=0)
        info = apply_npz(handle.model, adapter, strict=False)
        log(f"rsi 采样：adapter {Path(adapter).name} 覆盖 {info['restored']} 个挂点"
            f"（rank {rank} alpha {alpha:g}，缺 {len(info['missing'])}）")
    model = handle.model
    model.eval()
    model.config.use_cache = True
    eos = getattr(tok, "eos_token_id", None)
    eos = int(eos) if isinstance(eos, int) else -1
    dev = next(model.parameters()).device

    samples: list[dict] = []
    t0 = time.time()
    n_tok = 0
    for i, row in enumerate(prompts):
        ids = tok.encode(render(row["prompt"]), parse_special=True)
        room = int(max_new)
        if max_context:
            room = min(room, max(1, int(max_context) - len(ids) - 8))
        if room <= 0:
            log(f"  [skip] 题面 {len(ids)} token 超出 max_context {max_context}")
            continue
        torch.manual_seed(int(seed) + 1000 * int(round_) + i)
        t = torch.tensor([ids] * int(k), device=dev, dtype=torch.long)
        attn = torch.ones_like(t)
        with torch.inference_mode():
            out = model.generate(input_ids=t, attention_mask=attn, max_new_tokens=room,
                                 do_sample=True, temperature=float(temperature),
                                 top_p=float(top_p), num_beams=1, use_cache=True,
                                 pad_token_id=eos if eos >= 0 else 0,
                                 eos_token_id=eos if eos >= 0 else None)
        L = t.shape[1]
        for j in range(out.shape[0]):
            new = out[j, L:].tolist()
            # 批采样里先收尾的序列会被 pad_token_id（= eos）补齐 ⇒ 必须从**第一个** eos 截断，
            # 只剥最后一个会留下一串 `<|im_end|>`（2026-12-04 冒烟第一跑就是这样，回灌数据尾部
            # 带三个回合结束符）。
            if eos >= 0 and eos in new:
                new = new[:new.index(eos)]
                fin = "stop"
            else:
                fin = "length"
            n_tok += len(new)
            text = tok.decode(new, skip_special_tokens=False)          # 判分用（与考场同口径）
            train_text = tok.decode(new, skip_special_tokens=True)     # 回灌用（去掉特殊符号）
            s = evalgen.score(text, row["answer"], fin)
            samples.append(sample_record(
                row["prompt"], row["answer"], text, hit=s["hit"], clean=s["clean"],
                finish=fin, degenerate=s["degenerate"], content=s["content"],
                think=s["think"], round_=round_, idx=i * int(k) + j,
                train_text=train_text))
    wall = time.time() - t0
    stats = {"wall_s": round(wall, 1), "gen_tokens": n_tok, "n_prompts": len(prompts),
             "k": int(k), "temperature": float(temperature), "top_p": float(top_p),
             "channel": channel, "max_new": int(max_new),
             "tok_per_s": round(n_tok / wall, 1) if wall else None,
             "adapter": adapter or "base"}
    return {"samples": samples, "stats": stats}
