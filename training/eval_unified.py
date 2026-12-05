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


def npz_to_gguf_cached(src: Path) -> tuple[Path, dict]:
    """npz→GGUF **一次性缓存**（2026-12-05）：npz 是写一次不改的训练产物，
    同一份内容反复重转毫无意义（0.8B rank64 也要几十秒，35B 更久）。
    缓存键 = (size, mtime_ns)，文件落在**源 npz 旁边**——跨 `--work`、跨考场共享。
    返回 (gguf 路径, info)：命中时直接复用缓存文件，臂不再各拷一份。
    不同臂不同 src ⇒ 不同缓存路径，「按臂名唯一」的不变量由缓存键天然保证。
    info 仍读 npz 头拿 alpha/layers（日志与臂元数据需要）。"""
    st = src.stat()
    cache = src.with_name(f"{src.stem}.{st.st_size:x}.{st.st_mtime_ns:x}.lora.gguf")
    if not cache.is_file():
        tmp = cache.with_suffix(".tmp")
        info = npz_to_gguf(src, tmp)
        tmp.replace(cache)
        return cache, info
    z = np.load(str(src), allow_pickle=True)
    return cache, {"source": "npz(cache)", "alpha": float(z["alpha"]),
                   "layers": [int(x) for x in z["layers"]]}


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


def _arm_artifact(work: Path, name: str, ext: str) -> Path:
    """臂名 → 中间 gguf 路径。臂名是 `--arms` 里的 key，天然唯一；文件名不一定。

    两件事必须同时成立，否则「多臂一次评」会静默退化成「所有臂都是同一条」：
      * 不同臂绝不共用一个路径（以前按 `src.stem` 命名，`adapter.pt` 全撞在一起）；
      * 同一臂重复出现时不产生两份文件（`--arms a=x,a=y` 是调用错误，由调用方报）。
    """
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in name).strip("._")
    if not safe:
        raise SystemExit(f"臂名 {name!r} 不能用作文件名")
    return work / f"{safe}.gguf"


def _assert_distinct_arms(arms: list[dict]) -> None:
    """同一组里的臂必须**各自一份文件**，否则热换读到的还是上一条，而读数上看不出来。

    这个断言是被 2026-12-04 的静默事故换来的：三条臂的产物都叫 `adapter.pt`，
    中间 gguf 按源文件名命名 ⇒ 三次转换写同一个文件 ⇒ 三条臂全评最后一条，
    差分列 `[+N/-0]` 还会显示「变了」。宁可在这里停下，也不要产出看起来正常的错表。
    """
    by_name: dict[str, str] = {}
    by_path: dict[str, str] = {}
    for arm in arms:
        nm, src, gg = arm["name"], arm["src"], str(arm.get("gguf") or "")
        if nm in by_name and by_name[nm] != src:
            raise SystemExit(f"臂名重复：{nm!r} 同时指向 {by_name[nm]} 与 {src}；换一个 `名字=路径`")
        by_name[nm] = src
        if gg and gg in by_path and by_path[gg] != src:
            raise SystemExit(f"两条臂共用同一个 adapter 文件 {gg}（{by_path[gg]} 与 {src}）："
                             "换表会读到上一条的权重，读数不可信")
        if gg:
            by_path[gg] = src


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
        # npz 走**一次性缓存**（键 = size+mtime，落在源旁）：不同臂不同 src ⇒ 不同缓存
        # 路径，「多臂不得共用一个文件」的不变量由缓存键天然保证；同 src 两条臂仍会
        # 撞同一个缓存路径，被上面 `_assert_distinct_arms` 拦下。.pt 保持按臂名命名——
        # 历史坑（2026-12-04）：三条臂都叫 adapter.pt，按 src.stem 命名会互相覆盖。
        gg, conv = npz_to_gguf_cached(src)
        info.update(conv)
    elif ext == ".pt":
        gg = _arm_artifact(work, name, ext)
        info.update(pt_to_gguf(src, gg, pt_alpha))
    else:
        raise SystemExit(f"{src}：只认 .gguf / .npz / .pt")
    sig, layout = gguf_signature(str(gg))
    if not layout:
        raise SystemExit(f"{gg}：没有 lora_a 张量，不是 adapter")
    info.update(gguf=str(gg), signature=sig, layout=layout,
                n_modules=sum(len(v) for v in layout.values()), mib=round(gg.stat().st_size / 2**20, 2))
    return info


# ---------------------------------------------------------------- torch 后端
def _torch_arm(spec: str) -> dict:
    """torch 后端的臂：直接吃 `.pt`（bind/sft 的 state_dict），**不转 GGUF**。

    为什么要单独一条：`hf` 后端的产物没有引擎 arch（`bind.ENGINE_ARCH['hf'] is None`），
    既导不出 GGUF 也不能热换。以前统一考场只有引擎一条路 ⇒ 小模型训完无处可评，
    于是「训练与模型解耦」只做了一半。
    """
    import torch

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
    if src.suffix.lower() not in (".pt", ".safetensors", ".npz"):
        raise SystemExit(f"torch 后端只认 .pt / .safetensors / .npz（{src.name} 是 {src.suffix}）："
                         "GGUF 是引擎侧格式，请用 --backend engine")
    if src.suffix.lower() == ".npz":
        # MeZO 的 θ（引擎挂点命名）。rank/alpha 直接读 npz 里的记录 —— 换表前必须先按同一
        # rank inject，否则形状对不上；而「猜 alpha」等于换了一条缩放（见下面 .pt 那段）。
        z = np.load(str(src), allow_pickle=True)
        return {"name": name, "src": str(src), "rank": int(z["rank"]),
                "alpha": float(z["alpha"]), "tensors": len(z.files),
                "mib": round(src.stat().st_size / 2**20, 2), "format": "npz",
                "layers": [int(x) for x in z["layers"]]}
    sd = torch.load(str(src), map_location="cpu", weights_only=True)
    a_keys = [k for k in sd if k.endswith(".A")]
    if not a_keys:
        raise SystemExit(f"{src}：没有 `*.A` 张量，不是 LoRA state_dict")
    rank = int(sd[a_keys[0]].shape[0])
    # alpha 不在 state_dict 里（LoRALinear 在 inject 时就把 scale 固定了），只能从 training
    # 写的 meta 取；取不到就是 32 —— 与 sft.py 的默认一致。**alpha 猜错等于换了一条缩放**
    # （scale 差一倍 ⇒ 前向就不是同一个模型），所以这里要显式打出来。
    alpha = 0.0
    meta = src.with_suffix(".pt.meta.json")
    if meta.is_file():
        try:
            alpha = float(json.loads(meta.read_text(encoding="utf-8")).get("alpha") or 0)
        except (OSError, ValueError):
            alpha = 0.0
    return {"name": name, "src": str(src), "rank": rank, "alpha": alpha or 32.0,
            "tensors": len(sd), "mib": round(src.stat().st_size / 2**20, 2)}


def _npz_apply(model, path: str) -> dict:
    """MeZO 的 npz → 已注入模型（实现在 `mezo/torch_mezo.py`，训练与评测共用一份）。

    延迟 import：引擎那条路不该因为「评测脚本装了个 mezo 依赖」而在没有 torch 的机器上崩。
    """
    from torch_mezo import apply_npz

    return apply_npz(model, path)


def _run_torch(a, arms: list[dict], sets: list, budgets: dict, renders: dict,
               channels: list[str], out: dict, out_path: Path, tok) -> None:
    """一个模型、逐条换 adapter，判分与引擎那条路共用 `_run_set`。

    分组的含义在这里不同：torch 后端的臂全在同一条模型上（签名是 inject 决定的），
    所以没有「按表形状分组」，只有一条顺序：base → 各臂 → base 复测。
    """
    import torch

    from bind import bind as bind_model
    from torcheng import TorchEng

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
             "float32": torch.float32}[a.dtype]
    handle = bind_model(a.model_backend or "auto", model_dir=a.model,
                        device=torch.device(a.device), dtype=dtype, log=print)
    handle.freeze()          # 必须在 inject 之前（否则 adapter 一起被冻，见 bind.ModelHandle.freeze）
    first = arms[0]
    rank = a.inject_rank or first["rank"]
    alpha = a.inject_alpha or first["alpha"]
    if any(x["rank"] != rank for x in arms):
        raise SystemExit(f"同一组里的 adapter rank 不一致（{rank} vs "
                         f"{[x['rank'] for x in arms]}）：换 rank 必须另起一次评测")
    n_mod, s = handle.inject(rank=rank, alpha=alpha, targets=a.targets or "auto")
    print(f"lora: {n_mod} 模块, trainable {s['trainable']:,} ({s['pct']:.4f}%), "
          f"rank {rank} alpha {alpha}, targets {len(handle.targets)} 个", flush=True)
    eng = TorchEng(handle, tok, max_context=a.max_context, log=print)
    out["torch"] = {"model": a.model, "backend": handle.kind, "rank": rank, "alpha": alpha,
                    "targets": list(handle.targets), "n_modules": n_mod,
                    "trainable": s["trainable"], "dtype": a.dtype, "device": a.device}

    base_name = "base"
    seq: list[tuple[str, str | None]] = [(base_name, None)] + \
        [(x["name"], x["src"]) for x in arms]
    seq += [(f"{base_name}_repeat{i + 1}", None) for i in range(a.base_repeat)]
    for name, path in seq:
        if path and path.lower().endswith(".npz"):
            # zero() 先回基座：npz 只带训过的层，别让上一条臂的 B 留在其余层上。
            eng.zero()
            info_npz = _npz_apply(handle.model, path)
            print(f"  adapter {name}: MeZO npz 覆盖 {info_npz['restored']} 个挂点"
                  f"（层 {info_npz['layers']}）", flush=True)
        elif path:
            print(f"  adapter {name}: 载入 {eng.lora(path)} 张量", flush=True)
        else:
            eng.zero()
        res = out["results"].setdefault(name, {})
        t_arm = time.time()
        for ch in channels:
            for st in sets:
                nn_ = budgets[st["name"]][ch]
                rec = _run_set(eng, tok, renders[ch], st, nn_, a.max_context)
                res.setdefault(st["name"], {})[ch] = rec
                base = out["results"].get(base_name, {}).get(st["name"], {}).get(ch)
                print(f"  {name:>16s} {st['name']:<12s} [{ch}] "
                      f"{evalgen.summary(rec, base if name != base_name else None)}"
                      f"  {rec['wall_s']:>5.0f}s", flush=True)
        res["_wall_s"] = round(time.time() - t_arm, 1)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    out["torch"].update({"gen_calls": eng.calls, "gen_tokens": eng.gen_tokens,
                         "gen_wall_s": round(eng.wall_s, 1),
                         "tok_per_s": round(eng.gen_tokens / eng.wall_s, 1) if eng.wall_s else None})
    print(f"  torch 生成：{eng.calls} 次 / {eng.gen_tokens} token / {eng.wall_s:.0f}s", flush=True)
    eng.close()


# ---------------------------------------------------------------- 难度校准
def _calibrate(a, sets: list, budgets: dict, renders: dict, channels: list[str], tok,
               out: dict, out_path: Path) -> int:
    """只评 base，给每个题集一个「能不能判」的读数，并推荐落在 0.5 附近的那套。

    为什么要有它（2026-12-03，用户点出）：AIME 在 35B 基座上是 11/12，接近天花板 ——
    训练后掉到 7/12 是真的掉了，但只有 3 格余量，噪声与预算都能吃掉一半；换 0.8B 小模型
    更糟，基座直接 0/12（地板），「有没有影响」根本量不出来。**判据必须在 base 约一半的
    题集上取**，而「哪一套落在一半」是随基座规模变的，所以不能写死，只能量。

    输出三段：每套的 ok/total 与 p、可判性标记（地板 p<0.15 / 天花板 p>0.85 / 可判）、
    以及推荐（可判集合里 |p-0.5| 最小的一套，并列时取题多的）。
    """
    sets_p: dict[str, dict] = {}
    if a.backend == "torch":
        import torch

        from bind import bind as bind_model
        from torcheng import TorchEng

        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
                 "float32": torch.float32}[a.dtype]
        handle = bind_model(a.model_backend or "auto", model_dir=a.model,
                            device=torch.device(a.device), dtype=dtype, log=print)
        handle.freeze()
        eng = TorchEng(handle, tok, max_context=a.max_context, log=print)
        closer = eng.close
    else:
        work = out_path.parent / "_eval_unified"
        work.mkdir(parents=True, exist_ok=True)
        geo = clora.read_geometry(a.gguf)
        layout = clora.adapter_layout(geo, a.calib_projs)
        zero = work / "zero_calib.gguf"
        clora.write_adapter(str(zero), layout, clora.init_theta(layout, a.calib_rank, 0),
                            float(a.calib_alpha))
        eng, boot = launch_engine(_engine_args(a, str(zero)), str(work / "engine_calib.log"), str(zero))
        print(f"[校准] engine ready in {boot:.1f}s", flush=True)
        closer = eng.close
    try:
        for st in sets:
            cells = {}
            for ch in channels:
                rec = _run_set(eng, tok, renders[ch], st, budgets[st["name"]][ch], a.max_context)
                cells[ch] = rec
                p = rec["ok"] / max(1, rec["total"])
                sets_p.setdefault(st["name"], {})[ch] = {
                    "ok": rec["ok"], "total": rec["total"], "p": round(p, 4),
                    "finish": rec.get("finish"), "wall_s": rec.get("wall_s")}
                print(f"  {st['name']:<12s} [{ch}] base {rec['ok']}/{rec['total']}"
                      f"  p={p:.3f}  {rec.get('finish', '')}", flush=True)
    finally:
        closer()
    best = None
    for name, per in sets_p.items():
        for ch, v in per.items():
            p = v["p"]
            v["judge"] = ("floor" if p < 0.15 else "ceiling" if p > 0.85 else "usable")
            if v["judge"] == "usable" and (best is None or abs(p - 0.5) < abs(best[2] - 0.5)):
                best = (name, ch, p)
    out["calibration"] = sets_p
    out["recommend"] = ({"set": best[0], "channel": best[1], "p": best[2]} if best else None)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print("\n难度校准（判据要落在 p≈0.5；地板/天花板都判不出退化）：")
    for name, per in sets_p.items():
        for ch, v in per.items():
            print(f"  {name:<12s} [{ch}]  {v['ok']:>3}/{v['total']:<3} p={v['p']:.3f}  {v['judge']}")
    if best:
        print(f"\n推荐：{best[0]} / {best[1]}（p={best[2]:.3f}）")
    else:
        print("\n没有一套落在可判区（0.15–0.85）：这套基座上这些题集都判不出「有没有影响」，"
              "要么换难度、要么换题集")
    print(f"wrote {out_path}")
    return 0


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
    ap.add_argument("--arms", default="", help="name=path[,name=path…]；path 是 .gguf / .npz / .pt。"
                                                "--calibrate 时不需要（只评 base）")
    ap.add_argument("--calibrate", action="store_true",
                    help="只评 base，量每个题集落在「可判区」的哪里（p≈0.5 才判得出退化），"
                         "并推荐一套。判据随基座规模变 —— 同一套 AIME 对 35B 是 11/12（天花板）、"
                         "对 0.8B 是 0/12（地板），两次都量不出「有没有影响」。")
    ap.add_argument("--calib-rank", type=int, default=16, help="--calibrate 时 B=0 占位 adapter 的 rank")
    ap.add_argument("--calib-alpha", type=float, default=32.0)
    ap.add_argument("--calib-projs", default="out", choices=("out", "all"),
                    help="占位 adapter 覆盖哪些投影（只影响占位表的形状，不影响读数）")
    ap.add_argument("--ring", default="full", choices=("fast", "full"),
                    help="分环（2026-12-05）：fast = 拟合迭代期快环（id20,train21_v2,sud4_easy32 ·"
                         " 只 think_off；0.8B HF 后端 ~15 分钟）——多轮拟合、γ 调参、快速判死用；"
                         "数学与思考通道不在环内，**最终判定必须再跑 full**。"
                         "full = 全矩阵（id20,train21,math60 × 双通道）。"
                         "--sets/--channels 显式给出时以显式为准。")
    ap.add_argument("--sets", default=None, help="evalgen.SETS 里登记的题集名（缺省 = 按 --ring 取）")
    ap.add_argument("--channels", default=None, help="缺省 = 按 --ring 取")
    ap.add_argument("--max-new", type=int, default=0, help="覆盖所有题集×通道的预算（0=用登记值）")
    ap.add_argument("--max-context", type=int, default=0,
                    help="上下文上限。**0（默认）= 按题集预算自动算**：max(题面+预算) 向上取"
                         "1024 的倍数，封顶 32768（引擎 KV 按 32768 分配）。"
                         "写死 8192 会把预算悄悄压成残值 —— 数独登记 8192 预算时实际只拿到 "
                         "7959（题面 225 + 8 的保留），12 题全部在 `length` 处截断并被判 junk，"
                         "读数是『截断伪影』而不是『模型不会』（2026-12-02 查明）。")
    ap.add_argument("--prefill", default="8192")
    ap.add_argument("--system-prompt", default="")
    ap.add_argument("--reasoning-effort", default="", choices=("xhigh", "medium", "low", ""))
    ap.add_argument("--pt-alpha", type=float, default=0.0, help="反传 .pt 导出时的 alpha（0=读 .pt.meta.json）")
    ap.add_argument("--backend", default="engine", choices=("engine", "torch"),
                    help="decode 后端：engine = 引擎 GEN（37B/qwen4exp 唯一可选，能回写 adapter）；"
                         "torch = bind.py 的 HF 模型直接 generate（小模型 / 没有引擎 arch 的家族）。"
                         "两条后端的 prompt、预算、判分**是同一份代码**，但数值不跨后端比 —— "
                         "kernel 不同，逐 token 会有差异，只做同后端内的臂间比较。")
    ap.add_argument("--model", default="", help="--backend torch 的 HF 权重目录")
    ap.add_argument("--model-backend", default="auto", choices=("auto", "qwen4exp", "moefam", "hf"),
                    help="--backend torch 时交给 bind.py 的家族（auto = 按 config.json 的 model_type 判）")
    ap.add_argument("--device", default="cuda", help="--backend torch 的设备")
    ap.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    ap.add_argument("--targets", default="auto",
                    help="--backend torch 的挂载点；auto = 该模型实际存在的投影（bind.auto_targets）")
    ap.add_argument("--inject-rank", type=int, default=0, help="0 = 从 adapter 的 A 形状推断")
    ap.add_argument("--inject-alpha", type=float, default=0.0, help="0 = 读 adapter 的 meta（默认 32）")
    ap.add_argument("--base-repeat", type=int, default=0, help="每组末尾再把 base 评几遍（噪声底）")
    ap.add_argument("--engine", default=DEFAULTS["engine"])
    ap.add_argument("--pack", default=DEFAULTS["pack"])
    ap.add_argument("--gguf", default=DEFAULTS["gguf"])
    ap.add_argument("--expert-profile", default=DEFAULTS["expert_profile"])
    ap.add_argument("--root", default="", help="题集根目录（默认 evalgen.eval_root()）")
    ap.add_argument("--out", default="")
    ap.add_argument("--work", default="", help="转换产物与引擎日志的目录（默认 <out 同目录>/_eval_unified）")
    a = ap.parse_args()

    # 分环：--sets/--channels 没显式给就按环取（显式给了以显式为准）
    ring_sets, ring_channels = {"fast": ("id20,train21_v2,sud4_easy32", "think_off"),
                                "full": ("id20,train21,math60", "think_off,think_on")}[a.ring]
    if a.sets is None:
        a.sets = ring_sets
    if a.channels is None:
        a.channels = ring_channels
    if a.ring == "fast":
        print(f"[ring fast] sets={a.sets}  channels={a.channels}（数学/think_on 不在快环，"
              "判有效+无害达标后必须再跑 full）", flush=True)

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
    if not a.calibrate and not a.arms.strip():
        raise SystemExit("需要 --arms（或在 --calibrate 模式下只量 base）")
    if a.backend == "torch":
        if not a.model:
            raise SystemExit("--backend torch 需要 --model <HF 权重目录>")
        arms = [_torch_arm(spec) for spec in a.arms.split(",") if spec.strip()]
        groups = {"torch": arms}
        print(f"arms: {', '.join(x['name'] for x in arms)}"
              f"（torch 后端：单模型换 adapter，不起引擎）", flush=True)
    else:
        arms = [load_arm(spec, work, a.pt_alpha) for spec in a.arms.split(",") if spec.strip()]
        _assert_distinct_arms(arms)
        groups = {}
        for arm in arms:
            groups.setdefault(arm["signature"], []).append(arm)
        print(f"arms: {', '.join(x['name'] for x in arms)}（{len(groups)} 种表形状 ⇒ 起 {len(groups)} 次引擎）",
              flush=True)

    budgets = {st["name"]: {ch: (a.max_new or evalgen.budget(st["name"], ch)) for ch in channels} for st in sets}
    # tokenizer 与模板必须与后端同源：引擎路的词表在 pack 里，torch 路的词表在模型目录里。
    # 混用会静默把 prompt 编成另一串 id（vocab 不同就直接崩，同 vocab 不同 template 更糟 ——
    # 它能跑，只是量的不是同一道题）。
    if a.backend == "torch":
        from torcheng import hf_renderers

        tok, renders = hf_renderers(a.model, system=a.system_prompt,
                                    effort=a.reasoning_effort or None)
        tpl_note = "model tokenizer chat_template"
    else:
        tok = load_tokenizer(a.pack)
        renders = evalgen.channel_renderers(a.pack, system=a.system_prompt,
                                            reasoning_effort=a.reasoning_effort or None)
        tpl_note = "pack chat template"
    # 上下文上限必须容得下「最长题面 + 最大预算」，否则长预算题集会被静默压成残值。
    # 题面长度要 tokenize 才知道，这里按最大预算 + 4k 留量，再封顶到引擎的 32768。
    if not a.max_context:
        _max_budget = max((b for per in budgets.values() for b in per.values()), default=0)
        a.max_context = min(32768, _max_budget + 4096)
        print(f"max-context 自动: {a.max_context}（最大预算 {_max_budget} + 4096）", flush=True)
    protocol = evalgen.protocol(channels, budgets, [st["name"] for st in sets], system=a.system_prompt,
                                effort=a.reasoning_effort or None, max_context=a.max_context,
                                decode=("greedy T=0, torch generate (HF)" if a.backend == "torch"
                                        else "greedy T=0, engine GEN by ids"))
    protocol["template"] = tpl_note
    protocol["backend"] = a.backend
    out = {"protocol": protocol, "engine": {"exe": a.engine if a.backend == "engine" else None,
                                            "pack": a.pack, "gguf": a.gguf,
                                            "expert_profile": a.expert_profile, "prefill": a.prefill},
           "sets": {st["name"]: {k: v for k, v in st.items() if k != "rows"} for st in sets},
           "arms": {x["name"]: {k: v for k, v in x.items() if k not in ("layout", "signature")}
                    for x in arms},
           "results": {}, "t_start": time.time()}
    t_all = time.time()
    if a.calibrate:
        return _calibrate(a, sets, budgets, renders, channels, tok, out, out_path)
    if a.backend == "torch":
        _run_torch(a, arms, sets, budgets, renders, channels, out, out_path, tok)
        return _report(out, sets, channels, budgets, protocol, out_path, t_all)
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
    return _report(out, sets, channels, budgets, protocol, out_path, t_all)


def _report(out: dict, sets: list, channels: list[str], budgets: dict, protocol: dict,
            out_path: Path, t_all: float) -> int:
    """落盘后的汇总表 —— 两条后端共用，读数才并排得起来。"""
    print(f"\nwrote {out_path}   total {time.time() - t_all:.0f}s   protocol {protocol['version']}"
          f"   backend {protocol.get('backend', 'engine')}")
    if out.get("torch"):
        t = out["torch"]
        print(f"torch: {t.get('backend')} {t.get('model')}  rank {t.get('rank')} alpha {t.get('alpha')}"
              f"  {t.get('gen_calls')} 次生成 / {t.get('gen_tokens')} token"
              f" / {t.get('gen_wall_s')}s（{t.get('tok_per_s')} tok/s）")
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
