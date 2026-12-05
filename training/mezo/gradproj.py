"""gradproj.py — 零阶位移到底有没有「可用方向」：用**一次真梯度**把它量出来。

背景（2026-12-04 的 0.8B 穷尽扫描）：零阶 LoRA 在 k 扫描上不存在「有效且无害」的点 ——
id20 是 k 的阶跃函数（0.7→0.8 从 5/20 跳到 19/20），而 sud4 在 k=0.8 已经掉到 1/24。
两条曲线不重叠。但那是**行为**层面的事实，不能说明结构原因，也无法判断「换一条轨迹」会不会
有解。这个脚本量的是结构量：

    Δ = θ_T − θ₀                        （零阶走出来的位移，b 段）
    g_i = ∇_θ CE(能力锚第 i 批)           （θ₀ 处的一次真反向，能力敏感方向）
    cos_i = cos(Δ, ĝ_i)                  （位移在能力敏感方向上的投影）
    s   = cos(Δ, −ĝ_id)                  （位移与训练目标下降方向的一致度 = 信号）

`s` 是零阶的信噪比：真梯度下降方向若与 Δ 无关（s≈0），那 4000 步只是在 d 维里随机游走，
「任何缩放 k 都不能同时翻口与保能力」就是必然，不用再试配方。`|proj|/|Δ|` 是伤害的
一阶上界：把这几条 g 张成的子空间从 Δ 里减掉（θ′ = θ₀ + (I−PPᵀ)Δ），一阶意义上能力
CE 不变，而正交部分（含身份信号）原样保留 —— 这是 GPM/SGP（梯度投影记忆）在零阶上的
对应物，也是唯一能「不改轨迹就消掉侧伤」的候选手段。

用法（0.8B，GPU 上约 1 分钟一次反向批）：

    python training/mezo/gradproj.py \
      --model <HF 目录> --cap-data sud4_24.jsonl --cap-rows 4 --batches 6 \
      --arms fl=runs/fl_d2_cap10/adapter.npz --out-dir runs/proj

产物：`<out-dir>/<arm>.proj.npz`（与输入同键，b 段被投影过）与一行摘要。
"""

from __future__ import annotations

import argparse
import os
import pathlib as _p
import sys as _s

import numpy as np

_TRAIN = _p.Path(__file__).resolve().parents[1]
# `training/common/lora.py` 会盖掉 `training/lora.py`（bind.freeze 要的是后者），
# 所以 common 只能**追加**在末尾，不能插到前面。
for _d in (_TRAIN / "mezo", _TRAIN, _TRAIN / "backward", _TRAIN / "bench"):
    if str(_d) not in _s.path:
        _s.path.insert(0, str(_d))
if str(_TRAIN / "common") not in _s.path:
    _s.path.append(str(_TRAIN / "common"))

from encode import enc_answer, eos_id            # noqa: E402
from torch_mezo import _is_lora, bind_model      # noqa: E402
from torcheng import hf_renderers                # noqa: E402


def _read_npz(path: str) -> dict:
    """整份读进内存再关文件：Windows 上惰性句柄会锁文件（同 `apply_npz` 的坑）。"""
    with np.load(str(path), allow_pickle=True) as z:
        return {k: np.array(z[k], copy=True) for k in z.files}


def _pairs(model) -> dict[tuple[int, str], object]:
    """(层, 挂点) -> LoRALinear 模块；与 `apply_npz` 同一套配对规则。"""
    import re

    out = {}
    for name, mod in model.named_modules():
        if not _is_lora(mod):
            continue
        m = re.search(r"(?:^|\.)layers\.(\d+)\.(.+)$", name)
        if m:
            out[(int(m.group(1)), m.group(2))] = mod
    return out


def _load_rows(path: str, n: int) -> list[dict]:
    import json

    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"{path}：没有数据行")
    return rows[:n] if n else rows


def _seq_of(tok, render, it: dict, eos: int | None) -> tuple[list, int]:
    p = it.get("prompt") or it.get("question") or it.get("q") or ""
    a = it.get("answer") or it.get("response") or it.get("a") or ""
    if not p or not a:
        raise SystemExit(f"数据行缺 prompt/answer：{sorted(it)}")
    return enc_answer(tok, render, p, a, eos)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--targets", default="auto")
    ap.add_argument("--cap-data", required=True, help="能力锚（要保护的数据，如数独）")
    ap.add_argument("--cap-rows", type=int, default=4, help="每个梯度批用几行")
    ap.add_argument("--batches", type=int, default=6,
                    help="用几批不重叠的锚行 ⇒ 子空间维数 r（每批一次反向）")
    ap.add_argument("--id-data", default="", help="训练目标数据；给了就算 cos(Δ, −Ĝ_id)（信号）")
    ap.add_argument("--id-rows", type=int, default=21)
    ap.add_argument("--arms", required=True, help="名字=npz 路径，逗号分隔；或只给一条路径")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--min-proj-frac", type=float, default=0.01, metavar="F",
                    help="投影占比 |proj|/|Δ| 低于 F 就不写盘（默认 0.01）。"
                         "2026-12-04 实测：0.8B 上 |proj|/|Δ| = 0.0025 ⇒ 残差比 0.999997，"
                         "投影后的产物与母臂几乎逐位相同，评测它等于白跑（sud4 批 8 要 25 分钟）。"
                         "给 0 可强行写盘。")
    args = ap.parse_args(argv)

    import torch
    import bind as B

    def log(*a):
        print(*a, flush=True)

    tok, renders = hf_renderers(args.model, system="", effort=None)
    render = renders["think_off"]
    eos = eos_id(tok)

    class _A:                                   # bind_model 只吃三个字段
        model = args.model
        model_backend = "hf"
        device = args.device
        dtype = args.dtype

    handle = bind_model(_A, log=log)
    handle.freeze()
    n_mod, _st = handle.inject(targets=args.targets, rank=args.rank,
                               alpha=args.alpha, seed=args.seed)
    model = handle.model
    mods = _pairs(model)
    log(f"inject: {n_mod} 个 LoRA 模块，模型里配对到 {len(mods)} 个 (层,挂点)")

    arms = []
    for part in args.arms.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            nm, pth = part.split("=", 1)
        else:
            nm, pth = _p.Path(part).parent.name, part
        arms.append((nm.strip(), pth.strip()))
    if not arms:
        raise SystemExit("--arms 是空的")

    z0 = _read_npz(arms[0][1])
    blobs, keys, meta = {}, {}, {}
    for nm, pth in arms:
        z = z0 if pth == arms[0][1] else _read_npz(pth)
        b = {}
        for k in z:
            if len(k) > 1 and k[0] in "ab" and k[1] == "_":
                b[k] = z[k]
        if not b:
            raise SystemExit(f"{pth}：没有 a_/b_ 键")
        blobs[nm] = b
        keys[nm] = sorted(b)
        # rank / alpha / layers 是 `eval_unified` 判形状要用的，投影时不能丢
        meta[nm] = {k: z[k] for k in z if k not in b}

    # 空间 = 第 0 条臂的 b_ 键（a 段在 factors=b 的训练里恒等于 θ₀，不参与位移）
    bkeys = [k for k in keys[arms[0][0]] if k.startswith("b_")]
    if not bkeys:
        raise SystemExit("第 0 条臂没有 b_ 键（只训 A？本脚本只处理 factors=b）")
    shapes = [blobs[arms[0][0]][k].shape for k in bkeys]
    d = int(sum(int(np.prod(s)) for s in shapes))
    log(f"位移空间：{len(bkeys)} 个 B 段，d = {d:,}")

    def flat(vecs: dict, names: list[str]) -> np.ndarray:
        return np.concatenate([np.asarray(vecs[n], dtype=np.float32).ravel() for n in names])

    # ---- θ₀ 的 A 段校核：训练只动 B，A 应当与模型里那份逐位相同
    with torch.no_grad():
        for nm in blobs:
            worst = 0.0
            for k in bkeys:
                l, w = k[2:].split("_", 1)
                mod = mods.get((int(l), w))
                if mod is None:
                    continue
                a0 = blobs[nm][f"a_{l}_{w}"]
                worst = max(worst, float(np.abs(a0 - mod.A.detach().float().cpu().numpy()).max()))
            log(f"  {nm}: |A − A₀|max = {worst:.2e}" + ("" if worst < 1e-3 else "  ← 非零，A 也被训过？"))

    def grads(seqs: list[tuple[list, int]], tag: str) -> np.ndarray:
        """一批序列一次前向，返回 ∂(answer 段 CE 均值)/∂B 的展平向量。"""
        dev = next(model.parameters()).device
        L = max(len(s) for s, _ in seqs)
        ids = torch.zeros((len(seqs), L), dtype=torch.long, device=dev)
        am = torch.zeros((len(seqs), L), dtype=torch.long, device=dev)
        for i, (s, _) in enumerate(seqs):
            ids[i, :len(s)] = torch.as_tensor(s, dtype=torch.long, device=dev)
            am[i, :len(s)] = 1
        model.zero_grad(set_to_none=True)
        out = model(input_ids=ids, attention_mask=am, use_cache=False)
        logits = out.logits
        tot, ntok = 0.0, 0
        for i, (s, start) in enumerate(seqs):
            li = logits[i, start - 1:len(s) - 1].float()        # 预测 ids[t+1] 的位置
            tgt = torch.as_tensor(s[start:], dtype=torch.long, device=dev)
            tot = tot + torch.nn.functional.cross_entropy(li, tgt, reduction="sum")
            ntok += int(tgt.numel())
        loss = tot / max(ntok, 1)
        loss.backward()
        vec = []
        for k in bkeys:
            l, w = k[2:].split("_", 1)
            mod = mods.get((int(l), w))
            if mod is None:
                vec.append(np.zeros(int(np.prod(blobs[arms[0][0]][k].shape)), dtype=np.float32))
                continue
            g = mod.B.grad
            vec.append((torch.zeros_like(mod.B) if g is None else g).detach().float().cpu().numpy().ravel())
        model.zero_grad(set_to_none=True)
        v = np.concatenate(vec)
        log(f"  g[{tag}]: {len(seqs)} 行 {ntok} token，CE {float(loss):.4f}，|g| {np.linalg.norm(v):.4e}")
        return v

    rows = _load_rows(args.cap_data, 0)
    need = args.cap_rows * args.batches
    if len(rows) < need:
        raise SystemExit(f"锚只有 {len(rows)} 行，不够 {args.batches}×{args.cap_rows}")
    basis = []
    for i in range(args.batches):
        chunk = rows[i * args.cap_rows:(i + 1) * args.cap_rows]
        g = grads([_seq_of(tok, render, it, eos) for it in chunk], f"cap{i}")
        for u in basis:                                    # Gram-Schmidt，丢掉线性相关的那批
            g = g - float(g @ u) * u
        n = float(np.linalg.norm(g))
        if n < 1e-12:
            log(f"  g[cap{i}]: 与前 {len(basis)} 条线性相关，跳过")
            continue
        basis.append((g / n).astype(np.float32))
    if not basis:
        raise SystemExit("能力梯度全部退化，没法投影")
    P = np.stack(basis)                                    # (r, d)，行正交归一
    log(f"能力子空间：{P.shape[0]} 维（r/d = {P.shape[0] / d:.2e}）")

    if args.id_data:
        idrows = _load_rows(args.id_data, args.id_rows)
        gid = grads([_seq_of(tok, render, it, eos) for it in idrows], "id")
        gid_n = float(np.linalg.norm(gid))
        log(f"  训练目标梯度 |g_id| {gid_n:.4e}")
    else:
        gid = gid_n = None

    out_dir = args.out_dir or str(_p.Path(arms[0][1]).parent)
    os.makedirs(out_dir, exist_ok=True)

    log("")
    log(f"{'arm':<12s} {'|Δ|':>10s} {'|proj|/|Δ|':>11s} {'cos g_id':>9s} {'|Δ′|/|Δ|':>9s}")
    skipped = 0
    for nm, pth in arms:
        delta = flat(blobs[nm], bkeys).astype(np.float64)
        dn = float(np.linalg.norm(delta))
        if dn < 1e-12:
            log(f"{nm:<12s} {dn:10.3e}  位移为零，跳过")
            continue
        coef = P.astype(np.float64) @ delta               # 各方向投影系数
        proj = coef @ P.astype(np.float64)
        pn = float(np.linalg.norm(proj))
        resid = delta - proj
        cos_id = float("nan")
        if gid is not None and gid_n > 0:
            cos_id = float(-(delta @ gid.astype(np.float64)) / (dn * gid_n))
        frac = pn / dn
        log(f"{nm:<12s} {dn:10.4f} {frac:11.4f} {cos_id:9.4f} {np.linalg.norm(resid) / dn:9.4f}")

        # 投影占比太小 ⇒ 产物与母臂等价，评测它是白跑（2026-12-04 踩过：0.8B 上 0.0025）。
        if frac < args.min_proj_frac:
            skipped += 1
            log(f"  ⚠️ 投影占比 {frac:.4f} < --min-proj-frac {args.min_proj_frac:g}："
                f"Δ′ 与 Δ 几乎逐位相同（残差比 {np.linalg.norm(resid) / dn:.6f}），"
                f"**不写盘** —— 评测它只会得到母臂的读数。要强行写盘给 --min-proj-frac 0。")
            continue

        # 写回：a 段原样，b 段换成投影后的位移（θ₀ 的 b 恒为 0，所以 Δ′ 就是新的 b）
        out = dict(blobs[nm])
        pos = 0
        for k in bkeys:
            sh = blobs[nm][k].shape
            n_el = int(np.prod(sh))
            out[k] = resid[pos:pos + n_el].reshape(sh).astype(np.float32)
            pos += n_el
        for k, v in meta[nm].items():        # rank / alpha / layers 原样带走
            out[k] = v
        dst = os.path.join(out_dir, f"{nm}.proj.npz")
        np.savez(dst, **out)
        log(f"  → {dst}")
    if skipped == len(arms):
        log("")
        log(f"全部 {skipped} 条臂的投影占比都低于 {args.min_proj_frac:g} ⇒ "
            f"「把能力梯度子空间从 Δ 里减掉」这条路在这个几何上**不改变任何东西**。"
            f"这本身就是结论：位移几乎完全正交于能力梯度方向，"
            f"所以基于 CE 梯度的护栏/投影都拦不住零阶的侧伤。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
