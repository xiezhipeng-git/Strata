"""LoRA 可训范围：报告 + 对**真引擎**的双向一致性校验。

为什么需要它（2026-11-26）：哪些权重能挂 LoRA 由引擎的 LoRA 模块决定 —— 加载器
（engine/src/kernels/lora_adapters.cpp `load_lora_adapters`）自己持有三张表（qsa / gdn / shexp，
带 n_in/n_out），不在表里的张量直接拒载。训练侧却抄了三份互不一致的清单，而所有历史 run
实际只训过输出投影（MeZO 还是末 2 层：`--zo-layers 2` + 默认 `--zo-projs out`）。
现在三份清单都从 `common/lora.ENGINE_HOOKS` 派生；这个工具回答两个问题：

  1. 这条 run 到底能改多少权重？—— 各预设的 层数 / 模块数 / 可训维数 d（CPU，秒级）；
  2. 这份派生清单与手上这个引擎二进制一致吗？—— 起一次真引擎做双向校验（要 GPU 空闲）：

     Python ⊆ 引擎（含维度）：把 Python 的**全部**挂点（all+ffn，rank 1、B=0）写成 adapter
         交给引擎启动。加载器逐张量核对名字与形状（`lora_a must be [n_in, r] …`），
         起得来 = 每个挂点引擎都认、形状都对。
     引擎 ⊆ Python：往同一份 adapter 里塞一个不存在的挂名（`blk.<l>.zzz_probe.weight`）热换，
         引擎必须拒载，且拒绝信息里列出的清单（"the engine adapts only … on this layer"）
         必须与 Python 该层家族的挂点集合逐项相等。GDN 层、QSA 层各探一次。

     它**不**证明「每条前向路径都 apply 了每个挂点」。那一层靠另外两个实测：
     mezo.py 开跑前的 `check_adapter_effect`（B 随机化后 SCORE 读数必须变）和生成路径上
     「同一批 prompt、换 adapter 前后输出是否变化」的对照。2026-11-27 引擎补齐 lm_run
     与 q36 的共享专家挂点后，两条路径均已过这两项验证（见 common/lora.py 顶部注释）。

用法：
  python training/lora_scope.py                       # 只报范围（CPU）
  python training/lora_scope.py --engine              # + 真引擎双向校验（GPU 独占，约 30 s）
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
for _d in ("training", "training/mezo", "training/bench", "training/backward"):
    _p = _REPO / _d
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import lora as clora  # noqa: E402

DEFAULT_ENGINE = str(_REPO / "build-v0213-sync" / "strata.exe")
DEFAULT_PACK = r"D:/Admin/Documents/GitHub/Strata-data/packs/swift-iq3_xxs"
DEFAULT_GGUF = (r"D:/Admin/Documents/GitHub/Strata-data/models/swift-IQ3_XXS/"
                r"Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
DEFAULT_PROFILE = str(_REPO / "terminal" / "data" / "expert-profile.bin")
PROBES = ("zzz_probe",)      # 名字里的字符要在 [a-z_]（加载器用 %31[a-z_] 解析挂名）


# ---------------------------------------------------------------- 报告
def report(g: dict, rank: int, out=print) -> list[dict]:
    rows = []
    out(f"模型：{g['block_count']} 层，n_embd {g['embedding_length']}，QSA 每 {g['full_attention_interval']} 层一次，"
        f"rank {rank}")
    out("引擎 LoRA 模块适配的挂点（common.lora.ENGINE_HOOKS，唯一出处）：")
    for fam, hooks in clora.ENGINE_HOOKS.items():
        tag = "每层都有" if fam == "shexp" else ("全注意力层" if fam == "qsa" else "线性注意力层")
        loader_only = [h for h in hooks if h in clora.HOOKS_LOADER_ONLY]
        note = f"  ← {', '.join(loader_only)} 加载器认但 lm_run/q36 不 apply" if loader_only else ""
        out(f"  {fam:<5s}（{tag}）: " + "、".join(f"{h}←{hf}" for h, hf in hooks.items()) + note)
    out("")
    out(f"{'预设':<8s} {'模块':>6s} {'d 只训B':>12s} {'d A+B':>12s}   说明")
    notes = {"out": "历史路径：每层只挂输出投影", "all": "7 个注意力投影（每条前向路径都 apply）",
             "ffn": "共享专家三件（2026-11-27 起 lm_run/q36 也 apply）", "all+ffn": "引擎支持的全部"}
    for p in ("out", "all", "ffn", "all+ffn"):
        try:
            lay = clora.adapter_layout(g, p)
        except SystemExit as e:      # 合成几何 / 无 shared expert
            out(f"{p:<8s} —（{e}）")
            continue
        sb, sab = clora.scope_stats(lay, rank, "b"), clora.scope_stats(lay, rank, "ab")
        rows.append({"preset": p, "modules": sb["modules"], "d_b": sb["d"], "d_ab": sab["d"]})
        out(f"{p:<8s} {sb['modules']:>6d} {sb['d']:>12,d} {sab['d']:>12,d}   {notes[p]}")
    return rows


# ---------------------------------------------------------------- 真引擎双向校验
def _parse_only(msg: str) -> list[str] | None:
    """从加载器的拒绝信息里取出清单：'…: the engine adapts only a, b, c on this layer'。"""
    key = "the engine adapts only "
    i = msg.find(key)
    if i < 0:
        return None
    rest = msg[i + len(key):]
    j = rest.find(" on this layer")
    rest = rest[:j] if j >= 0 else rest
    return [x.strip() for x in rest.split(",") if x.strip()]


def check_engine(g: dict, a, work: Path, out=print) -> int:
    """返回 0 = 两个方向都过；1 = 有不一致（逐条打出来）；2 = 没法判（引擎没给可解析的拒绝信息）。"""
    from types import SimpleNamespace

    from common.runtime import launch_engine

    work.mkdir(parents=True, exist_ok=True)
    full = clora.adapter_layout(g, "all+ffn")
    theta = clora.init_theta(full, 1, 0)
    zero = work / "scope_zero.gguf"
    clora.write_adapter(str(zero), full, theta, 1.0)
    n_mod = sum(len(v) for v in full.values())
    args = SimpleNamespace(engine=a.engine_exe, pack=a.pack, gguf=a.gguf, expert_profile=a.expert_profile,
                           prefill=a.prefill, max_context=a.max_context, init_adapter=str(zero))
    eng, boot = launch_engine(args, str(work / "scope_engine.log"), str(zero))
    bad = 0
    try:
        out(f"[Python ⊆ 引擎] 全部 {n_mod} 个模块（rank 1、B=0）的 adapter：引擎 {boot:.1f}s 接受并启动"
            " ⇒ 每个挂点引擎都认、形状都对")
        interval = max(int(g["full_attention_interval"]), 2)
        seen_fams: dict[str, int] = {}
        for l in range(g["block_count"]):                 # 每个家族探第一层
            fam = "qsa" if l % interval == interval - 1 else "gdn"
            seen_fams.setdefault(fam, l)
        for fam, l in sorted(seen_fams.items(), key=lambda kv: kv[1]):
            n = g["embedding_length"]
            probe = copy.deepcopy(full)
            probe[l][PROBES[0]] = (n, n)                  # 引擎表里不存在的挂名
            th = copy.deepcopy(theta)
            th[l][PROBES[0]] = (np.zeros((1, n), dtype=np.float32), np.zeros((n, 1), dtype=np.float32))
            path = work / f"scope_probe_{fam}.gguf"
            clora.write_adapter(str(path), probe, th, 1.0)
            try:
                eng.lora(str(path))
            except RuntimeError as e:
                msg = str(e)
                names = _parse_only(msg)
                want = list(clora.ENGINE_HOOKS[fam]) + list(clora.ENGINE_HOOKS["shexp"])
                if names is None:
                    out(f"[引擎 ⊆ Python] {fam} 层 {l}：引擎拒载了伪造挂名，但拒绝信息无法解析，判不了：\n    {msg[:300]}")
                    bad = max(bad, 2)
                    continue
                extra = sorted(set(names) - set(want))
                miss = sorted(set(want) - set(names))
                if not extra and not miss:
                    out(f"[引擎 ⊆ Python] {fam} 层 {l}：伪造挂名被拒；引擎清单 {len(names)} 项与 Python 逐项相同 ✓")
                else:
                    bad = 1
                    out(f"[引擎 ⊆ Python] {fam} 层 {l}：不一致 ✗   引擎多出 {extra}   Python 多出 {miss}\n    {msg[:300]}")
            else:
                bad = 1
                out(f"[引擎 ⊆ Python] {fam} 层 {l}：引擎**接受**了伪造挂名 {PROBES[0]} ✗ "
                    "（加载器不校验挂名 —— 这样的引擎会静默忽略它不认识的表）")
    finally:
        eng.close()
    if bad == 0:
        out("一致：训练侧清单与这个引擎二进制的可适配范围相同。")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", default=DEFAULT_GGUF, help="基座 GGUF（量几何）")
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--engine", action="store_true", help="起真引擎做双向一致性校验（GPU 独占）")
    ap.add_argument("--engine-exe", default=DEFAULT_ENGINE)
    ap.add_argument("--pack", default=DEFAULT_PACK)
    ap.add_argument("--expert-profile", default=DEFAULT_PROFILE)
    ap.add_argument("--prefill", default="auto")
    ap.add_argument("--max-context", type=int, default=2048)
    ap.add_argument("--work", default=str(_REPO / ".workbuddy" / "tmp" / "idrun" / "runs" / "_lora_scope"),
                    help="校验用的临时 adapter 与引擎日志放哪（默认在评测结果旁边，不进仓库）")
    a = ap.parse_args()

    g = clora.read_geometry(a.gguf)
    report(g, a.rank)
    if not a.engine:
        print("\n（加 --engine 起真引擎做双向一致性校验；需要 GPU 空闲）")
        return 0
    print("")
    return check_engine(g, a, Path(a.work))


if __name__ == "__main__":
    raise SystemExit(main())
