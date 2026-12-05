"""把一条 entry（prompt 里的 harness）内化进 LoRA 挂点 —— BaseRSI 内环的 CLI。

teacher = 同一模型 + entry（system prompt）；student = 同一模型不带 entry。目标是让 student
在**不带** entry 的时候答得像 teacher。全程只做前向：

    每轮   每条响应：teacher 一次前向（取各层输出）                  ── ReGap
           每层：  student 截断前向到该层 → 特征 = down_proj 的输入    ── 特征
                   目标 = teacher 层输出 − student 层输出（响应位置）
                   零目标 = 本任务 prompt 段 + 域外请求的全部位置       ── ReKey（key 的等价物）
                   ridge_lowrank → (A, B) 写进该层的 LoRA
           γ 扫描：留出 dev 上按命中数选步长（原文的 strength 线搜索）
    下一轮 把 student 自己的回答并进响应集合，全部重算（见包说明第 3 条）

产物 `--out` 是 MeZO 同款 npz：统一考场里 `eval_unified.py --backend torch --arms name=…npz`
一行就能评，与反传 / MeZO 的臂并表。

与原文的差别、无害性的来源：见 `training/basersi/__init__.py`。这里只放机制。

  PYTHONUTF8=1 python training/basersi/inner.py --model <HF 目录> \
      --prompts train.jsonl --dev-prompts dev.jsonl --null-prompts null.jsonl \
      --entry "…" --rank 64 --rounds 2 --out runs/<tag>/adapter.npz
"""

from __future__ import annotations

import argparse
import json
import pathlib as _p
import re
import sys
import time

import numpy as np
import torch

HERE = _p.Path(__file__).resolve().parent
for _d in (HERE, HERE.parent, HERE.parent / "bench"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from fit import ridge_lowrank, to_npz  # noqa: E402  同目录、bare import（与 torch_mezo.py 一致）

# 挂点 → HF 模块相对名。v1 只开 down：特征 = 该层既有神经元的激活 a(x) = silu(gate(x))·up(x)
# （down_proj 的输入，非线性特征）；目标 = 整块的输出 gap（teacher 层输出 − student 层输出）。
HOOKS = {"down": "mlp.down_proj"}


class _Stop(Exception):
    """截断前向用：在下一层的 pre-hook 里抛出，这一层之后的状态用不到。"""


def _first(x):
    x = x[0] if isinstance(x, (tuple, list)) else x
    while x.dim() > 2:
        x = x[0]
    return x


def evenly(n: int, k: int) -> torch.Tensor:
    """[0, n) 里等距取 ≤ k 个位置。确定性：同一份输入两次跑出同一个 adapter。"""
    if n <= k:
        return torch.arange(n)
    return torch.unique(torch.linspace(0, n - 1, k).round().long())


def split_content(text: str) -> str:
    """答案段 = 第一个 ``` 之后（与 common/evalgen.score 同一口径：只看答案段）。"""
    return text.split("```", 1)[1] if "```" in text else text


def read_prompts(path: str) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if "prompt" not in r:
                raise SystemExit(f"{path}: 每行要有 prompt 字段（别的字段不读）")
            out.append(r)
    if not out:
        raise SystemExit(f"{path}: 一行 prompt 都没有")
    return out


class Lab:
    """一台 HF 模型 + 注入好的 LoRA + 两条渲染器（teacher 带 entry，student 不带）。"""

    def __init__(self, a):
        import bind as B
        from torcheng import TorchEng, hf_renderers

        self.h = B.bind("hf", model_dir=a.model, device=torch.device(a.device),
                        dtype=torch.bfloat16, log=print)
        self.h.freeze()                     # 必须在 inject 之前（bind.ModelHandle.freeze 的约定）
        self.rel = HOOKS[a.hooks]
        n, s = self.h.inject(targets=(self.rel,), rank=a.rank, alpha=float(a.rank), seed=a.seed)  # scale = 1
        self.n_mod, self.trainable = n, s
        tok, rend_t = hf_renderers(a.model, system=a.entry)      # hf_renderers 返回的已经是 HFTok
        _, rend_s = hf_renderers(a.model)
        self.tok, self.rt, self.rs = tok, rend_t["think_off"], rend_s["think_off"]
        self.body = self.h.body
        self.layers = list(self.body.layers)
        self.L = len(self.layers)
        self.dev = next(self.h.model.parameters()).device
        pat = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")
        self.mods: dict[int, object] = {}
        for name, mod in self.h.model.named_modules():
            m = pat.search(name)
            if m and m.group(2) == self.rel and hasattr(mod, "A") and hasattr(mod, "B") and hasattr(mod, "scale"):
                self.mods[int(m.group(1))] = mod
        missing = [l for l in range(self.L) if l not in self.mods]
        if missing:
            raise SystemExit(f"模型里第 {missing[:4]} 层找不到挂点 {self.rel}"
                             f"（{self.h.model.config.model_type} 的 MLP 不叫这个名字？）")
        for l, m in self.mods.items():
            if abs(float(m.scale) - 1.0) > 1e-9:
                raise SystemExit(f"层 {l}: scale={float(m.scale)} ≠ 1 —— 本写入器按 scale=1 分解 ΔW")
        self.eng = TorchEng(self.h, self.tok, max_context=a.max_context, log=print)
        self.n_fwd = 0
        self.fwd_s = 0.0

    # -------------------------------------------------- θ 的读写
    def zero(self) -> None:
        with torch.no_grad():
            for m in self.mods.values():
                m.B.zero_()

    def set_ab(self, l: int, A: torch.Tensor, B: torch.Tensor) -> None:
        m = self.mods[l]
        with torch.no_grad():
            m.A.copy_(A.to(m.A.dtype))
            m.B.copy_(B.to(m.B.dtype))

    def snapshot_b(self) -> dict[int, torch.Tensor]:
        return {l: m.B.detach().float().clone() for l, m in self.mods.items()}

    def rescale_b(self, gamma: float, ref: dict[int, torch.Tensor]) -> None:
        """B ← γ·B₀（γ 扫描来回切；B₀ 由 snapshot_b 给）。"""
        with torch.no_grad():
            for l, m in self.mods.items():
                m.B.copy_((ref[l] * gamma).to(m.B.dtype))

    def theta(self) -> dict[int, dict[str, tuple[np.ndarray, np.ndarray]]]:
        th: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
        with torch.no_grad():
            for l, m in sorted(self.mods.items()):
                th[l] = {self.rel: (m.A.detach().float().cpu().numpy().copy(),
                                    m.B.detach().float().cpu().numpy().copy())}
        return th

    # -------------------------------------------------- 前向
    def enc(self, text: str) -> list[int]:
        return list(self.tok.t(text, add_special_tokens=False)["input_ids"])

    def gen(self, ids: list[int], n: int) -> tuple[list[int], str]:
        new, _ms = self.eng.gen(list(ids), int(n))
        return new, str(self.eng.last_finish or "")

    def answer(self, prompt: str, n: int) -> str:
        """student（不带 entry，当前 θ）贪心回答 → 答案段文本。评测与采样走同一条生成路径。"""
        new, _ = self.gen(self.enc(self.rs(prompt)), n)
        return split_content(self.tok.decode(new, skip_special_tokens=True))

    @staticmethod
    def _hook_out(store, key):
        def _h(_mod, _inp, out):
            store[key] = _first(out)
        return _h

    @staticmethod
    def _hook_feat(store):
        def _h(_mod, args):
            store["x"] = args[0]
        return _h

    @staticmethod
    def _raise(_mod, _args):
        raise _Stop()

    def _tick(self, t0: float) -> None:
        self.n_fwd += 1
        self.fwd_s += time.perf_counter() - t0

    @torch.inference_mode()
    def teacher_out(self, ids: list[int], start: int) -> torch.Tensor:
        """teacher 全程前向；返回各层输出在 [start, T) 的隐状态 (L, T−start, H)，float32。"""
        outs: dict = {}
        hs = [layer.register_forward_hook(self._hook_out(outs, l)) for l, layer in enumerate(self.layers)]
        t0 = time.perf_counter()
        try:
            self.body(input_ids=torch.tensor([ids], device=self.dev), use_cache=False)
        finally:
            for h in hs:
                h.remove()
        self._tick(t0)
        return torch.stack([outs[l][start:].float() for l in range(self.L)])

    @torch.inference_mode()
    def student_pass(self, ids: list[int], l: int) -> tuple[torch.Tensor, torch.Tensor]:
        """student 截断前向到第 l 层（含）。返回 (该层挂点的输入特征 (T, D), 第 l 层输出 (T, H))。"""
        feats: dict = {}
        out: dict = {}
        hs = [self.mods[l].register_forward_pre_hook(self._hook_feat(feats)),
              self.layers[l].register_forward_hook(self._hook_out(out, "h"))]
        if l + 1 < self.L:
            hs.append(self.layers[l + 1].register_forward_pre_hook(self._raise))
        t0 = time.perf_counter()
        try:
            self.body(input_ids=torch.tensor([ids], device=self.dev), use_cache=False)
        except _Stop:
            pass
        finally:
            for h in hs:
                h.remove()
        self._tick(t0)
        return _first(feats["x"]).float(), out["h"].float()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF 权重目录")
    ap.add_argument("--prompts", required=True, help="域内训练 prompt（jsonl，取 prompt 字段）")
    ap.add_argument("--dev-prompts", default="", help="留出的域内 prompt：选 λ 与 γ 用，不进回归")
    ap.add_argument("--null-prompts", default="", help="域外 prompt（jsonl）：全部位置目标为 0")
    ap.add_argument("--entry", required=True, help="teacher 的 entry（system prompt）")
    ap.add_argument("--word", default="xiezhipeng-git", help="dev 上判命中的目标串")
    ap.add_argument("--hooks", default="down", choices=tuple(HOOKS))
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--lam", default="0.03,0.3,3", help="岭回归 λ 网格（按留出 explained 选）")
    ap.add_argument("--steps", default="0.5,0.75,1,1.5,2", help="γ 网格（按 dev 命中数选）")
    ap.add_argument("--w-ctx", type=float, default=0.25, help="域内 prompt 段的总权重（零目标）")
    ap.add_argument("--w-null", type=float, default=0.25, help="域外位置的总权重（零目标）")
    ap.add_argument("--gen-new", type=int, default=128, help="采样回答的生成预算")
    ap.add_argument("--null-pos", type=int, default=48, help="每条域外记录取多少个位置")
    ap.add_argument("--dev-gen", type=int, default=20, help="γ 扫描用几条 dev prompt")
    ap.add_argument("--layers", default="all", help="all 或 0,23")
    ap.add_argument("--max-context", type=int, default=4096)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t_start = time.time()
    lams = tuple(float(x) for x in a.lam.split(",") if x.strip())
    steps = tuple(float(x) for x in a.steps.split(",") if x.strip())
    if not (0.0 <= a.w_ctx and 0.0 <= a.w_null and a.w_ctx + a.w_null < 1.0):
        raise SystemExit("--w-ctx / --w-null 都要 ≥ 0 且两者之和 < 1（域内样本要有权重）")

    lab = Lab(a)
    tr_rows = read_prompts(a.prompts)
    dev_rows = read_prompts(a.dev_prompts) if a.dev_prompts else []
    null_rows = read_prompts(a.null_prompts) if a.null_prompts else []
    layers = list(range(lab.L)) if a.layers == "all" else sorted({int(x) for x in a.layers.split(",")})
    if not dev_rows and len(steps) > 1:
        raise SystemExit("γ 扫描需要 --dev-prompts（没有留出集就不知道选哪一步）")
    print(f"[lab  ] {lab.L} 层 · 挂点 {lab.rel} · rank {a.rank}（scale 1）· 域内 {len(tr_rows)} / "
          f"留出 {len(dev_rows)} / 域外 {len(null_rows)} 条 · 写 {layers[0]}–{layers[-1]} 层", flush=True)

    def mk(rows: list[dict], is_dev: bool) -> list[dict]:
        out = []
        for r in rows:
            p, pt = lab.enc(lab.rs(r["prompt"])), lab.enc(lab.rt(r["prompt"]))
            if p[-3:] != pt[-3:]:
                raise SystemExit(f"两条渲染的收尾 token 不同：{p[-3:]} vs {pt[-3:]}（模板不一致）")
            out.append({"q": r["prompt"], "P": len(p), "Pt": len(pt), "dev": is_dev,
                        "resps": [], "tout": {}, "base": None})
        return out

    # ------------------------------------------------ 1. 域内记录 + teacher 的回答；域外记录 + 基座自己的回答
    lab.zero()
    t0 = time.time()
    tr, dev = mk(tr_rows, False), mk(dev_rows, True)
    for rec in tr + dev:
        y, _ = lab.gen(lab.enc(lab.rt(rec["q"])), a.gen_new)
        rec["resps"].append({"ids": y, "src": "teacher"})
    nulls = []
    for r in null_rows:
        p = lab.enc(lab.rs(r["prompt"]))
        y, _ = lab.gen(p, a.gen_new)
        nulls.append({"q": r["prompt"], "ids": p + y})
    t_gen0 = time.time() - t0
    print(f"[gen  ] teacher 回答 {len(tr) + len(dev)} 条 + 域外回答 {len(nulls)} 条：{t_gen0:.0f}s", flush=True)

    # ------------------------------------------------ 2. 逐轮
    gamma, history = 1.0, []
    for rnd in range(1, a.rounds + 1):
        t_r = time.time()
        if rnd == 2:      # 原文：前两轮重放 teacher 与**未编辑** student 的回答
            lab.zero()
            for rec in tr + dev:
                y, _ = lab.gen(lab.enc(lab.rs(rec["q"])), a.gen_new)
                rec["resps"].append({"ids": y, "src": "student"})
        elif rnd > 2:    # 之后并入已编辑 student 的回答（上一轮的 adapter 还在模型里）
            for rec in tr + dev:
                y, _ = lab.gen(lab.enc(lab.rs(rec["q"])), a.gen_new)
                rec["resps"].append({"ids": y, "src": f"edited@{rnd - 1}"})
            lab.zero()
        n_resp = sum(len(r["resps"]) for r in tr + dev)
        for rec in tr + dev:
            for k, rs_ in enumerate(rec["resps"]):
                rec["tout"][k] = lab.teacher_out(lab.enc(lab.rt(rec["q"])) + rs_["ids"], rec["Pt"])
        t_teach = time.time() - t_r
        # 逐层串行拟合：第 l 层拟合时，前 l 层的编辑已经在模型里
        per_layer = []
        t_l0 = time.time()
        for l in layers:
            Xp, Yp, Xc, Xn, Xv, Yv = [], [], [], [], [], []
            for rec in tr + dev:
                for k, rs_ in enumerate(rec["resps"]):
                    x, sout = lab.student_pass(lab.enc(lab.rs(rec["q"])) + rs_["ids"], l)
                    gap = rec["tout"][k][l] - sout[rec["P"]:]
                    if rec["dev"]:
                        Xv.append(x[rec["P"]:]), Yv.append(gap)
                    else:
                        Xp.append(x[rec["P"]:]), Yp.append(gap)
                        Xc.append(x[:rec["P"]])
            for nrec in nulls:
                x, _ = lab.student_pass(nrec["ids"], l)
                Xn.append(x[evenly(len(nrec["ids"]), a.null_pos).to(x.device)])
            nulls_w = [(torch.cat(Xc), a.w_ctx)]
            if Xn:
                nulls_w.append((torch.cat(Xn), a.w_null))
            res = ridge_lowrank(torch.cat(Xp), torch.cat(Yp), nulls_w, rank=a.rank, lambdas=lams,
                                Xv=torch.cat(Xv) if Xv else None, Yv=torch.cat(Yv) if Yv else None)
            lab.set_ab(l, res["A"], res["B"])
            per_layer.append({k: v for k, v in res.items() if k not in ("A", "B")} | {"layer": l})
        t_fit = time.time() - t_l0
        d_all = float(np.sqrt(sum(d["d_fro"] ** 2 for d in per_layer)))
        expl = [d["explained"] for d in per_layer]
        print(f"[r{rnd} ] {n_resp} 条响应 · 拟合 {len(layers)} 层 {t_fit:.0f}s（teacher 前向 {t_teach:.0f}s）  "
              f"‖ΔW‖={d_all:.2f}  explained(留出) 均值 {np.mean(expl):+.3f} 最低 {np.min(expl):+.3f}  "
              f"λ∈{sorted({d['lam'] for d in per_layer})}  累计前向 {lab.n_fwd} 次/{lab.fwd_s:.0f}s", flush=True)
        for d in per_layer[:: max(1, len(per_layer) // 6)]:
            print(f"        l{d['layer']:>2d} explained {d['explained']:+.3f} λ={d['lam']} ‖ΔW_l‖={d['d_fro']:.2f} "
                  f"漏能 {d['leak_ratio']:.3f}", flush=True)
        # γ 扫描：留出 dev 上按命中数选步长（并列取离 1 最近的）
        B0 = lab.snapshot_b()
        dev_scan = dev[: a.dev_gen]
        best = None
        for g in steps:
            lab.rescale_b(g, B0)
            hit = sum(int(a.word in lab.answer(rec["q"], a.gen_new)) for rec in dev_scan)
            cand = (hit, -abs(g - 1.0), g)
            if best is None or cand[:2] > best[:2]:
                best = cand
            print(f"        γ={g:<5} dev 命中 {hit}/{len(dev_scan)}", flush=True)
        gamma = best[2]
        lab.rescale_b(gamma, B0)
        hit_full = sum(int(a.word in lab.answer(rec["q"], a.gen_new)) for rec in dev)
        history.append({"round": rnd, "n_resp": n_resp, "gamma": gamma, "dev_hit": hit_full, "dev_n": len(dev),
                        "d_fro": d_all, "explained_mean": float(np.mean(expl)), "explained_min": float(np.min(expl)),
                        "per_layer": per_layer, "fit_s": round(t_fit, 1), "round_s": round(time.time() - t_r, 1)})
        print(f"[r{rnd} ] γ*={gamma}  留出 dev 全量命中 {hit_full}/{len(dev)}  本轮 {time.time() - t_r:.0f}s", flush=True)

    # ------------------------------------------------ 3. 落盘（B 里已含 γ）
    out = _p.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **to_npz(lab.theta(), rank=a.rank, alpha=float(a.rank)))
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
    meta = {"entry": a.entry, "rank": a.rank, "alpha": float(a.rank), "rounds": a.rounds, "gamma": gamma,
            "hooks": [a.hooks], "layers": layers, "lam": list(lams), "steps": list(steps),
            "w_ctx": a.w_ctx, "w_null": a.w_null, "n_train": len(tr), "n_dev": len(dev), "n_null": len(nulls),
            "gen_new": a.gen_new, "null_pos": a.null_pos, "history": history,
            "wall_s": round(time.time() - t_start, 1), "gen0_s": round(t_gen0, 1),
            "n_fwd": lab.n_fwd, "fwd_s": round(lab.fwd_s, 1), "peak_gib": round(peak, 2),
            "model": a.model, "trainable": lab.trainable, "n_modules": lab.n_mod}
    # scoreboard 约定键（bench/scoreboard.py::_mode_algo / _rounds / _secs 直接读）：
    # 训练秒 = 采集（初始生成 + teacher 前向）+ 拟合，dev-γ 扫描是评测性质、不计入。
    meta["mode"] = "定向回归"
    meta["algo"] = f"ReGap+ReKey(gamma={gamma:g})"
    meta["data"] = str(_p.Path(a.prompts).resolve())
    meta["data_rows"] = len(tr)
    meta["steps"] = a.rounds
    meta["rows_per_step"] = len(tr)
    meta["train_secs"] = round(meta["gen0_s"] + meta["fwd_s"]
                               + sum(r.get("fit_s", 0) for r in history), 1)
    out.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[done ] {out}  γ={gamma}  墙钟 {meta['wall_s']}s  前向 {lab.n_fwd} 次  显存峰值 {peak:.1f} GiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
