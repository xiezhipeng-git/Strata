"""统一考场：任意条 adapter（零阶 / 反传的产物都行）在同一把尺子上量，两条通道都报。

为什么要它（2026-11-26 审查）：`.workbuddy/tmp/idrun/` 下有十来个评测脚本，思考开关、
生成预算、打分文本、prompt 对齐各写各的，总表里的数因此不可横比。这个入口只有一个口径
——`common/evalgen.py`，零阶线的回环内评测（`report.eval_step`）与反传线的 `--eval-only`
判分走的是同一个模块。

锁死的四条（写在每份结果的 `protocol` 里）：
  1. 通道：`think_off`（空思考段、直答）与 `think_on`（模型先写思考段）都量；
  2. 预算：按题集 × 通道登记在 `evalgen.SETS`（`--max-new` 可覆盖，覆盖值进 protocol）；
  3. 判分：只看 `</think>` 之后的答案段；只在 think 里出现记 `think_only`、不算对；
  4. prompt：与 `mezo.py` 同一份 `load_template`，按 ids 交给引擎 GEN，贪心（T=0）。

每条 adapter 都经**引擎**评（反传的 .pt 先导出成 GGUF）—— 两条路线不在不同的 decode
路径上比较。引擎的 `LORA` 热换只接受与启动时同形状的表，所以按「张量集合 + 形状」分组，
每组起一次引擎：启动时加载该组的 B=0 适配器（= 基座），先评 base，再逐条换表。

用法：
  python training/eval_unified.py --arms mezo_ce=runs/x/final.gguf,bwd_sft=runs/y.pt \\
      --sets id20,train21,math60 --out runs/unified_eval.json
  .gguf 直接用；.npz（mezo.py --out 的产物）与 .pt（sft.py 的存盘）在这里转成 GGUF。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
for _d in ("training", "training/mezo", "training/bench", "training/backward"):
    _p = _REPO / _d
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

from common import evalgen  # noqa: E402
from common import lora as clora  # noqa: E402   adapter 几何 / 写盘（它把 terminal/tools 放进 sys.path）
from common.chat import load_tokenizer  # noqa: E402
from common.runtime import launch_engine  # noqa: E402

_DATA = Path(r"D:/Admin/Documents/GitHub/Strata-data")
DEFAULTS = {
    "engine": str(_REPO / "build-v0213-sync" / "strata.exe"),
    "pack": str(_DATA / "packs" / "swift-iq3_xxs"),
    "gguf": str(_DATA / "models" / "swift-IQ3_XXS"
                / "Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"),
    "expert_profile": str(_REPO / "terminal" / "data" / "expert-profile.bin"),
}


# ---------------------------------------------------------------- adapter 载入
def gguf_signature(path: str) -> tuple[str, dict]:
    """(签名, layout)。签名 = 张量名与形状的有序串 —— 引擎热换只认同签名。"""
    from gguf_reader import GGUFFile

    f = GGUFFile(path)
    layout: dict[int, dict[str, tuple[int, int]]] = {}
    parts = []
    for t in sorted(f.tensors, key=lambda t: t.name):
        parts.append(f"{t.name}:{'x'.join(map(str, t.shape))}")
        name = t.name
        if not (name.startswith("blk.") and name.endswith(".lora_a")):
            continue
        _, l, which, _w, _ = name.split(".")
        layout.setdefault(int(l), {})[which] = (int(t.shape[0]), 0)
    for t in f.tensors:
        name = t.name
        if name.startswith("blk.") and name.endswith(".lora_b"):
            _, l, which, _w, _ = name.split(".")
            if int(l) in layout and which in layout[int(l)]:
                n_in = layout[int(l)][which][0]
                layout[int(l)][which] = (n_in, int(t.shape[1]))
    return "|".join(parts), layout


def _write_zero(path: Path, layout: dict, rank: int, alpha: float) -> None:
    """B=0 的适配器：与基座逐值相同（ΔW = s·B·A = 0），引擎启动用它占住表的形状。
    rank / alpha 取同组第一条真 adapter 的 —— 引擎热换只认同形状、同缩放语义的表。"""
    clora.write_adapter(str(path), layout, clora.init_theta(layout, rank, 0), alpha)


def npz_to_gguf(src: Path, dst: Path) -> dict:
    """`mezo.py --out` 的 npz → GGUF。键：layers / alpha / a_<l>_<which> / b_<l>_<which>。"""
    z = np.load(str(src), allow_pickle=True)
    alpha = float(z["alpha"])
    layers = [int(x) for x in z["layers"]]
    theta: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    layout: dict[int, dict[str, tuple[int, int]]] = {}
    for l in layers:
        for k in z.files:
            if not k.startswith(f"a_{l}_"):
                continue
            which = k[len(f"a_{l}_"):]
            a, b = z[k], z[f"b_{l}_{which}"]
            theta.setdefault(l, {})[which] = (np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32))
            layout.setdefault(l, {})[which] = (int(a.shape[1]), int(b.shape[0]))
    clora.write_adapter(str(dst), layout, theta, alpha)
    return {"source": "npz", "alpha": alpha, "layers": layers}


def pt_to_gguf(src: Path, dst: Path, alpha: float) -> dict:
    """`sft.py` 存的 .pt → GGUF（`backward/lora_to_gguf.py`，训练侧同一份映射）。
    被丢弃的模块（引擎不适配的挂点）原样记下 —— 那意味着引擎评的模型 ≠ torch 训的模型。"""
    import torch  # noqa: E402  只有反传产物才需要 torch
    import lora_to_gguf  # noqa: E402

    meta = src.with_suffix(".pt.meta.json")
    if not alpha and meta.is_file():
        try:
            alpha = float(json.loads(meta.read_text(encoding="utf-8")).get("alpha") or 0) or 0
        except (OSError, ValueError):
            alpha = 0
    alpha = alpha or 32.0
    sd = torch.load(str(src), map_location="cpu")
    r = lora_to_gguf.write_adapter({k: v.detach().float().cpu() for k, v in sd.items()},
                                   str(dst), alpha=alpha)
    info = {"source": "pt", "alpha": alpha, "skipped": list(r.get("skipped") or []),
            "tensors": r.get("tensors"), "layers": r.get("layers")}
    if info["skipped"]:
        names = sorted({".".join(s.split(" (")[0].split(".")[-2:]) for s in info["skipped"]})
        print(f"  ! {src.name}：{len(info['skipped'])} 个 LoRA 模块引擎不适配、已丢弃"
              f"（{', '.join(names[:6])}{'…' if len(names) > 6 else ''}）"
              f" ⇒ 引擎评的不是 torch 训出来的那个模型", flush=True)
    return info


def load_arm(spec: str, work: Path, pt_alpha: float) -> dict:
    # `name=path` 或光给 path（名字取文件名）
    if "=" in spec:
        name, path = spec.split("=", 1)
        name = name.strip() or Path(path.strip()).stem
    else:
        name, path = Path(spec.strip()).stem, spec
    src = Path(path.strip())
    if not src.is_absolute():
        alt = Path.cwd() / src
        src = alt if alt.exists() else _REPO / src
    if not src.is_file():
        raise SystemExit(f"找不到 adapter：{path}")
    work.mkdir(parents=True, exist_ok=True)
    ext = src.suffix.lower()
    info: dict = {"name": name, "src": str(src)}
    if ext == ".gguf":
        gg = src
    elif ext == ".npz":
        gg = work / f"{src.stem}.gguf"
        info.update(npz_to_gguf(src, gg))
    elif ext == ".pt":
        gg = work / f"{src.stem}.gguf"
        info.update(pt_to_gguf(src, gg, pt_alpha))
    else:
        raise SystemExit(f"{src}：只认 .gguf / .npz / .pt")
    sig, layout = gguf_signature(str(gg))
    if not layout:
        raise SystemExit(f"{gg}：没有 lora_a 张量，不是 adapter")
    info.update(gguf=str(gg), signature=sig, layout=layout,
                n_modules=sum(len(v) for v in layout.values()), mib=round(gg.stat().st_size / 2**20, 2))
    return info


# ---------------------------------------------------------------- 主流程
def _engine_args(a, init_adapter: str):
    from types import SimpleNamespace
    return SimpleNamespace(engine=a.engine, pack=a.pack, gguf=a.gguf, expert_profile=a.expert_profile,
                           prefill_chunk=a.prefill, max_context=a.max_context, init_adapter=init_adapter)


def _run_set(eng, tok, render, st: dict, max_new: int, max_context: int) -> dict:
    from _eval_hard import success_eval
    if st["kind"] == "sudoku":
        return evalgen.eval_sudoku(eng, tok, render, st["rows"], max_new, max_context)
    t0 = time.time()
    ok, tot, det = success_eval(eng, tok, render, st["rows"], max_new, max_context=max_context)
    return evalgen.record(ok, tot, det, time.time() - t0, level_rows=[r.get("level") for r in st["rows"]])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", required=True, help="name=path[,name=path…]；path 是 .gguf / .npz / .pt")
    ap.add_argument("--sets", default="id20,train21,math60", help="evalgen.SETS 里登记的题集名")
    ap.add_argument("--channels", default="think_off,think_on")
    ap.add_argument("--max-new", type=int, default=0, help="覆盖所有题集×通道的预算（0=用登记值）")
    ap.add_argument("--max-context", type=int, default=8192)
    ap.add_argument("--prefill", default="8192")
    ap.add_argument("--system-prompt", default="")
    ap.add_argument("--reasoning-effort", default="", choices=("xhigh", "medium", "low", ""))
    ap.add_argument("--pt-alpha", type=float, default=0.0, help="反传 .pt 导出时的 alpha（0=读 .pt.meta.json）")
    ap.add_argument("--base-repeat", type=int, default=0, help="每组末尾再把 base 评几遍（噪声底）")
    ap.add_argument("--engine", default=DEFAULTS["engine"])
    ap.add_argument("--pack", default=DEFAULTS["pack"])
    ap.add_argument("--gguf", default=DEFAULTS["gguf"])
    ap.add_argument("--expert-profile", default=DEFAULTS["expert_profile"])
    ap.add_argument("--root", default="", help="题集根目录（默认 evalgen.eval_root()）")
    ap.add_argument("--out", default="")
    ap.add_argument("--work", default="", help="转换产物与引擎日志的目录（默认 <out 同目录>/_eval_unified）")
    a = ap.parse_args()

    channels = [c for c in a.channels.split(",") if c]
    bad = [c for c in channels if c not in evalgen.CHANNELS]
    if bad:
        raise SystemExit(f"--channels 只认 {evalgen.CHANNELS}，收到 {bad}")
    sets = []
    for name in [x for x in a.sets.split(",") if x]:
        rows, meta = evalgen.load_set(name, a.root)
        sets.append(dict(meta, rows=rows))
        print(f"set {name}: {len(rows)} rows  预算 off/on {meta['budget']['think_off']}/{meta['budget']['think_on']}",
              flush=True)

    out_path = Path(a.out or (evalgen.eval_root() / "runs" / "unified_eval.json"))
    if not out_path.is_absolute():
        out_path = _REPO / out_path
    work = Path(a.work) if a.work else out_path.parent / "_eval_unified"
    arms = [load_arm(spec, work, a.pt_alpha) for spec in a.arms.split(",") if spec.strip()]
    groups: dict[str, list[dict]] = {}
    for arm in arms:
        groups.setdefault(arm["signature"], []).append(arm)
    print(f"arms: {', '.join(x['name'] for x in arms)}（{len(groups)} 种表形状 ⇒ 起 {len(groups)} 次引擎）",
          flush=True)

    budgets = {st["name"]: {ch: (a.max_new or evalgen.budget(st["name"], ch)) for ch in channels} for st in sets}
    tok = load_tokenizer(a.pack)
    renders = evalgen.channel_renderers(a.pack, system=a.system_prompt,
                                        reasoning_effort=a.reasoning_effort or None)
    protocol = evalgen.protocol(channels, budgets, [st["name"] for st in sets], system=a.system_prompt,
                                effort=a.reasoning_effort or None, max_context=a.max_context)
    out = {"protocol": protocol, "engine": {"exe": a.engine, "pack": a.pack, "gguf": a.gguf,
                                            "expert_profile": a.expert_profile, "prefill": a.prefill},
           "sets": {st["name"]: {k: v for k, v in st.items() if k != "rows"} for st in sets},
           "arms": {x["name"]: {k: v for k, v in x.items() if k not in ("layout", "signature")}
                    for x in arms},
           "results": {}, "t_start": time.time()}
    t_all = time.time()
    for gi, (sig, group) in enumerate(groups.items()):
        for arm in group:
            arm["group"] = gi
            out["arms"][arm["name"]]["group"] = gi
        zero = work / f"zero_g{gi}.gguf"
        first = group[0]
        _write_zero(zero, first["layout"], clora.read_adapter_rank(first["gguf"]),
                    clora.read_adapter_alpha(first["gguf"]))
        rank = clora.read_adapter_rank(first["gguf"])
        eng, boot = launch_engine(_engine_args(a, str(zero)), str(work / f"engine_g{gi}.log"), str(zero))
        print(f"[组 {gi}] engine ready in {boot:.1f}s（{first['n_modules']} 个模块，rank {rank}）", flush=True)
        try:
            base_name = "base" if gi == 0 else f"base_g{gi}"      # 多组时 base 各存各的，不互相覆盖
            seq: list[tuple[str, str | None]] = [(base_name, None)] + [(x["name"], x["gguf"]) for x in group]
            seq += [(f"{base_name}_repeat{i + 1}", None) for i in range(a.base_repeat)]
            for name, path in seq:
                if path:
                    eng.lora(path)           # 同签名才能热换；不同签名在另一组里另起引擎
                res = out["results"].setdefault(name, {})
                for ch in channels:
                    for st in sets:
                        n = budgets[st["name"]][ch]
                        rec = _run_set(eng, tok, renders[ch], st, n, a.max_context)
                        res.setdefault(st["name"], {})[ch] = rec
                        base = out["results"].get(base_name, {}).get(st["name"], {}).get(ch)
                        print(f"  {name:>16s} {st['name']:<12s} [{ch}] "
                              f"{evalgen.summary(rec, base if name != base_name else None)}"
                              f"  {rec['wall_s']:>5.0f}s", flush=True)
                # 每条臂评完就落盘：长跑中途挂掉，已评的数还在
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        finally:
            eng.close()
    out["t_end"] = time.time()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")

    # ---- 汇总表 ----
    print(f"\nwrote {out_path}   total {time.time() - t_all:.0f}s   protocol {protocol['version']}")
    for st in sets:
        print(f"\n[{st['name']}]  " + "   ".join(
            f"{ch}(预算 {budgets[st['name']][ch]})" for ch in channels))
        for name, res in out["results"].items():
            cells = res.get(st["name"], {})
            if not cells:
                continue
            # 对照同组的 base（arm 记了组号；没记的退化为 `base`）
            ref = None if name.startswith("base") else \
                out["results"].get(_base_of(out, name), {}).get(st["name"], {})
            print(f"  {name:>16s}  " + "   ".join(
                evalgen.summary(cells[ch], ref.get(ch) if ref else None)
                for ch in channels if ch in cells))
    return 0


def _base_of(out: dict, name: str) -> str:
    """某条臂对照的 base 名（同组）。"""
    gi = out["arms"].get(name, {}).get("group")
    return "base" if gi in (None, 0) else f"base_g{gi}"


if __name__ == "__main__":
    raise SystemExit(main())
