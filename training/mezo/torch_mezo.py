"""torch_mezo.py — MeZO 的第二条后端：HF/torch，θ 在内存里换。

为什么需要它（2026-12-03）：`mezo.py` 只走引擎（`--gguf` 必需），而 0.8B 没有引擎 arch，
「用 0.8B 快速修算法」这条路直接断了。但引擎在零阶里只承担两件事：

    score(seq) -> 逐位置 logp        gen(ids) -> 生成        lora(path) -> 换 θ

其中 `lora(path)` 是「写 adapter 文件 + 让引擎热加载」—— 换到 torch 上完全不必经过磁盘：
LoRA 的 A/B 是模型里的两个 `nn.Parameter`，θ 也就是同样的两个 numpy 数组，
`copy_` 进去就是换表。于是后端差异被压到一个 `set_theta` 上：**算法、估计量、
动量、步长上限、诊断全部不动**（`zo/optim.Mezo` 本来就只认 θ 与 `loss_fn`）。

分工：
  * `lora_layout` / `theta_from_model` —— layout 的唯一出处从「GGUF 几何」换成
    「已注入的 LoRALinear 实测形状」。形状必须实测：`adapter_layout` 按引擎的
    挂点命名（attn_qkv / ssm_out…）算，HF 侧叫 `q_proj` / `linear_attn.in_proj_qkv`，
    两套名字对不上，硬映射一次就会在 hybrid 模型上错位。
  * `TorchMezoEng` —— `TorchEng`（bench 层，评测已在用）+ `score` + `set_theta`。
    `gen` / `gen_batch` / `last_finish` 直接继承，**不重写**：评测与训练必须走同一条
    生成路径，否则「训练时 logp 涨了、评测没涨」又要重查一遍。

口径差异（必须写进结果，不许跨后端并表）：
  * 引擎 SCORE 是 fp32 head log-softmax，这里也是 fp32，但矩阵乘走 bf16 的模型权重 ⇒
    同一序列的绝对值可与引擎差 ~1e-2 nats。零阶只吃**差分**，且方向在同一后端内比较，
    所以这不影响训练；**跨后端比 logp 绝对值没有意义**（与 torch/引擎评测那条规矩同源）。
  * `keep` 参数（引擎只算被选中行的 head）在这里被忽略：`engine_keep` 的前提是
    「未选位置的贡献恒等于 0」，全算与只算选中行在数学上逐位相同；0.8B 上 head 很便宜，
    省下来的是引擎侧 15.4 s 那种量级，不值得为它在两条后端间分叉。
"""

from __future__ import annotations

import pathlib as _p
import sys as _s
import time

import numpy as np

for _d in (_p.Path(__file__).resolve().parent,
           _p.Path(__file__).resolve().parents[1],
           _p.Path(__file__).resolve().parents[1] / "backward",
           _p.Path(__file__).resolve().parents[1] / "bench"):
    if str(_d) not in _s.path:
        _s.path.insert(0, str(_d))


def torch_projs(spec: str) -> str:
    """把引擎侧的 `--zo-projs` 预设翻成 torch 侧的过滤名。

    两套预设不是同一份清单：引擎的 "out" 是「每层只挂本族的输出投影」（GGUF 挂点命名），
    torch 侧注入的是 `bind.auto_targets` 选出的全部叶子（hybrid 模型会并上 in_proj_*/out_proj）。
    所以 "all" 与 "all+ffn" 在这里都落到 "all"（注入什么就训什么，与反传侧默认对齐）；
    "out"/"ffn"/"attn" 按名字过滤，语义近似、不是逐挂点等价 —— 需要历史可比时用 "out"。
    """
    s = (spec or "all").strip()
    if s in ("all", "all+ffn"):
        return "all"
    return s


def _torch_dtype(name: str):
    import torch

    m = {"bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
         "float16": torch.float16, "fp16": torch.float16,
         "float32": torch.float32, "fp32": torch.float32}
    if name not in m:
        raise SystemExit(f"未知 --dtype {name!r}（可选 bfloat16 / float16 / float32）")
    return m[name]


def bind_model(args, log=print):
    """按 `--model` + `--model-backend` 建 ModelHandle（与 train.py 走同一套 bind）。"""
    import bind as B

    return B.bind(args.model_backend, model_dir=args.model,
                  device=args.device, dtype=_torch_dtype(args.dtype), log=log)


def _is_lora(mod) -> bool:
    """鸭子类型判 LoRALinear：不 import 具体类，避免 `bench` ↔ `lora` 的循环依赖。"""
    return hasattr(mod, "A") and hasattr(mod, "B") and hasattr(mod, "scale") \
        and hasattr(mod, "base")


def lora_layout(model, projs: str = "all") -> dict[int, dict[str, tuple[int, int]]]:
    """layer -> {投影名 -> (n_in, n_out)}，全部从**已注入模块**量出来。

    `projs` 只做名字过滤（默认 all = 注入时 auto 选好的那些一个不丢）：
      all   全部挂载点
      attn  名字里带 attn / q_proj / k_proj / v_proj / o_proj / in_proj / out_proj
      ffn   名字里带 mlp / gate_proj / up_proj / down_proj / shared_expert
      out   只留输出投影（GGUF 的 out 预设对应物，对比历史 run 时才用）
    层号取模块名里的 `layers.<i>`；拿不到层号的模块**报错**而不是塞进第 0 层 ——
    塞错层会让 `--zo-layers 2` 更新到另一批模块，而日志上看不出来。
    """
    import re

    pat = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")
    key_attn = ("attn", "q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj")
    key_ffn = ("mlp", "gate_proj", "up_proj", "down_proj", "shared_expert", "expert")

    def keep(name: str) -> bool:
        if projs == "all":
            return True
        low = name.lower()
        if projs == "attn":
            return any(k in low for k in key_attn)
        if projs == "ffn":
            return any(k in low for k in key_ffn)
        if projs == "out":
            return low.endswith("out_proj") or low.endswith("o_proj")
        raise SystemExit(f"未知 --zo-projs {projs!r}（torch 后端支持 all/attn/ffn/out）")

    layout: dict[int, dict[str, tuple[int, int]]] = {}
    for name, mod in model.named_modules():
        if not _is_lora(mod) or not keep(name):
            continue
        m = pat.search(name)
        if not m:
            raise SystemExit(f"LoRA 模块 {name!r} 的名字里没有 `layers.<i>.`："
                             "torch 后端的层号只能从模块名取，请检查 inject 的挂载方式")
        layer, rel = int(m.group(1)), m.group(2)
        n_in, n_out = int(mod.A.shape[1]), int(mod.B.shape[0])
        if rel in layout.setdefault(layer, {}) and layout[layer][rel] != (n_in, n_out):
            raise SystemExit(f"层 {layer} 的挂点 {rel} 出现两次且形状不同：{layout[layer][rel]} vs "
                             f"{(n_in, n_out)}")
        layout[layer][rel] = (n_in, n_out)
    if not layout:
        raise SystemExit("模型里没有 LoRALinear：torch 后端的 MeZO 要求先 inject（bind.ModelHandle.inject）")
    return layout


def theta_from_model(model, layout: dict, projs: str = "all") -> dict:
    """θ₀ = 模型当前那份 A/B（A 是 inject 时的随机基、B 全零）。

    为什么不另造 θ：`init_theta` 用的是 numpy 的 rng，模块里的 A 用的是 torch 的局部
    Generator —— 两个随机基不是同一个。B=0 时 ΔW=0 看不出差别，但第一步之后 A 就参与
    数值，θ 与模型对不上等于「进程内 θ 是一个投影基、前向用的是另一个」。这里直接读回来，
    唯一的要求是 inject 之后、任何 set_theta 之前调用。
    """
    pat = __import__("re").compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")
    theta: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for name, mod in model.named_modules():
        if not _is_lora(mod):
            continue
        m = pat.search(name)
        if not m:
            continue
        layer, rel = int(m.group(1)), m.group(2)
        if rel not in layout.get(layer, {}):
            continue                      # 被 --zo-projs 过滤掉的挂点不进 θ
        theta.setdefault(layer, {})[rel] = (
            mod.A.detach().float().cpu().numpy().copy(),
            mod.B.detach().float().cpu().numpy().copy())
    missing = [(l, w) for l, ws in layout.items() for w in ws if w not in theta.get(l, {})]
    if missing:
        raise SystemExit(f"layout 里有 {len(missing)} 个挂点在模型里找不到（前 3 个：{missing[:3]}）")
    return theta


def apply_npz(model, path, *, strict: bool = True) -> dict:
    """把 `mezo.py --out` 的 npz（**引擎**挂点命名）灌进已注入的模型，返回摘要。

    为什么不直接 `load_lora_state`：npz 的键是 `a_<层>_<引擎挂点名>`（`mlp.down_proj`、
    `linear_attn.in_proj_qkv`…），而 state_dict 要的是 `<模块全名>.A`。两套命名没有公共
    前缀，只能按「层号 + 相对名」在模型里实测配对；配不上就报错，不猜。

    `strict=False` 时允许 npz 的某个挂点在模型里缺失（跳过并计数）—— 用于
    「训练时 `--zo-projs out`、评测时 `--targets auto`」这种挂点集合不同的情况。
    """
    import torch

    # `np.load` 的 npz 是**惰性**的：成员在第一次取用时才读，文件句柄一直开着。
    # Windows 上这会锁住文件（删不掉/覆盖不了），所以整份读进内存后就关掉。
    with np.load(str(path), allow_pickle=True) as _z:
        layers = [int(x) for x in _z["layers"]]
        ablob = {k: np.array(_z[k], copy=True) for k in _z.files if k[0] in "ab" and "_" in k}
        rank0, alpha0 = int(_z["rank"]), float(_z["alpha"])
    by_key: dict[tuple[int, str], object] = {}
    for name, mod in model.named_modules():
        if not _is_lora(mod):
            continue
        m = __import__("re").search(r"(?:^|\.)layers\.(\d+)\.(.+)$", name)
        if m:
            by_key[(int(m.group(1)), m.group(2))] = mod

    done, missing = 0, []
    with torch.no_grad():
        for l in layers:
            for k in [x for x in ablob if x.startswith(f"a_{l}_")]:
                w = k[len(f"a_{l}_"):]
                mod = by_key.get((l, w))
                if mod is None:
                    if strict:
                        avail = sorted(x[1] for x in by_key if x[0] == l)
                        raise SystemExit(f"层 {l} 挂点 {w!r} 在模型里找不到（该层可用：{avail[:6]}…）")
                    missing.append((l, w))
                    continue
                a = torch.from_numpy(ablob[k]).to(mod.A.dtype)
                b = torch.from_numpy(ablob[f"b_{l}_{w}"]).to(mod.B.dtype)
                if tuple(a.shape) != tuple(mod.A.shape) or tuple(b.shape) != tuple(mod.B.shape):
                    raise SystemExit(f"层 {l} 挂点 {w}: npz A{a.shape}/B{b.shape} ≠ "
                                     f"模块 A{tuple(mod.A.shape)}/B{tuple(mod.B.shape)}（rank 换了？）")
                mod.A.copy_(a)
                mod.B.copy_(b)
                done += 1
    if not done:
        raise SystemExit(f"{path}：没有可恢复的挂点（键名不是 a_<层>_<挂点名>？）")
    return {"layers": layers, "restored": done, "missing": missing,
            "rank": rank0, "alpha": alpha0}


class TorchMezoEng:
    """`EngineMezo` 认的引擎形状，底下一台 HF 模型。

    只补两件引擎有、`TorchEng` 没有的东西：`score` 与 `set_theta`。
    `swap` 在 mezo.py 里会先看有没有 `set_theta`：有 ⇒ 内存换表（不写 adapter、不重启）；
    没有 ⇒ 老路（写 .gguf 交给引擎热加载）。
    """

    def __init__(self, handle, tok, *, max_context: int = 0, alpha: float = 16.0, log=print):
        from bench.torcheng import TorchEng

        self._eng = TorchEng(handle, tok, max_context=max_context, log=log)
        self.handle = handle
        self.model = handle.model
        self.tok = tok
        self.alpha = float(alpha)
        self.max_context = int(max_context or 0)
        self._mods: dict[tuple[int, str], tuple[object, object]] = {}
        self._flat_plan: dict | None = None      # set_theta 的快路计划（见 _build_flat_plan）
        self.n_set = 0
        self.wall_s = 0.0

    # ---------------------------------------------------------------- 引擎形状
    @property
    def last_finish(self) -> str:
        return self._eng.last_finish

    @last_finish.setter
    def last_finish(self, v: str) -> None:
        self._eng.last_finish = v

    def gen(self, ids: list[int], max_new: int):
        return self._eng.gen(ids, max_new)

    def gen_batch(self, ids_list: list[list[int]], max_new: int):
        return self._eng.gen_batch(ids_list, max_new)

    def close(self) -> None:
        """接口对齐：引擎要关进程，这里什么都不用关（θ 已经落在模型参数里）。"""

    def enable_replay(self, on: bool) -> None:
        """接口对齐：引擎的 replay 是「长上下文下不重复预填 prompt」的缓存开关。

        torch 这边没有预填缓存这回事（每次 `score` 都是一次完整 forward，`use_cache=False`），
        所以它是 no-op —— 但要**存在**：`run()` 无条件调它，缺一个方法就把整条训练线在
        第一步之前停掉（2026-12-03 首次 smoke 就是这样）。
        """

    # ---------------------------------------------------------------- 换 θ
    def set_theta(self, theta: dict, layout: dict, alpha: float | None = None) -> None:
        """把 θ（numpy A/B）灌进模型的 LoRA 参数。`layers` 子集也接受，缺的层当「没动」。

        这里刻意**不做任何数值变换**：θ 的 A 是 `(r, n_in)`、B 是 `(n_out, r)`，与
        `LoRALinear` 的参数同形同序；scale（= alpha/r）已经在模块里，θ 存的是原始参数。
        `alpha` 只在**与注入时不一致**时告警 —— 换了 scale 等于换了 adapter，读数不可比，
        但不该直接崩（历史 npz 里 alpha 只是记录值）。
        """
        torch = self._eng._torch
        if alpha is not None and abs(float(alpha) - self.alpha) > 1e-9:
            print(f"警告：swap 的 alpha {float(alpha):g} ≠ 注入时的 {self.alpha:g}；"
                  "scale 由注入时定，这里的 alpha 不生效（θ 存原始 A/B）", flush=True)
        dev = next(self.model.parameters()).device
        dt = next(self.model.parameters()).dtype
        sig = [(int(l), str(w)) for l, projs in theta.items() for w in projs]
        plan = self._flat_plan
        if plan is None or plan["sig"] != sig:
            plan = self._build_flat_plan(theta, layout, dev, dt, sig)
            self._flat_plan = plan
        # 一条 flat 缓冲接一次 H2D，再在卡上按计划铺回 372 个参数 —— 见 _build_flat_plan
        # 的耗时说明（逐张量 from_numpy+to+copy_ 的 35 ms/次是零阶一步里最大的一块固定开销）。
        src = plan["src"]
        for i, (l, w) in enumerate(plan["keys"]):
            a, b = theta[l][w]
            src[2 * i] = np.asarray(a).reshape(-1)
            src[2 * i + 1] = np.asarray(b).reshape(-1)
        with torch.no_grad():
            buf = torch.from_numpy(np.concatenate(src)).to(device=dev, dtype=dt)
            flat = plan["flat"]
            if tuple(buf.shape) != tuple(flat.shape):      # 形状在计划期已校验，这里只是兜底
                raise SystemExit(f"flat 缓冲 {tuple(flat.shape)} 与 θ {tuple(buf.shape)} 不一致（rank 换了？）")
            flat.copy_(buf)
            torch._foreach_copy_(plan["params"], plan["views"])
            self.n_set += len(plan["params"])
            if not plan["checked"]:
                # 一次性自检：拿第 0 个参数和老的逐张量路径比一遍。之后每步都走快路，
                # 万一将来换 dtype/设备（bf16 逐元素 cast 行为一致）能立刻炸出来。
                p0, v0 = plan["params"][0], plan["views"][0]
                old = torch.from_numpy(np.ascontiguousarray(src[0]).reshape(v0.shape)).to(device=dev, dtype=dt)
                if not torch.equal(p0, old):
                    raise SystemExit("set_theta：flat 快路与逐张量路径结果不一致（自检失败）")
                plan["checked"] = True
        # 灌完刻意**不** sync：下一步前向自己会等，提前 sync 只是把两段耗时挪个位置。

    def _build_flat_plan(self, theta: dict, layout: dict, dev, dt, sig: list) -> dict:
        """把 θ 的 372 个 (A,B) 排进一条 flat 缓冲，并缓存「参数 ↔ 缓冲视图」的对应。

        为什么要有（2026-12-05 实测，0.8B / 全 24 层 rank4）：一次 `set_theta` 走老的
        逐张量路径要 **34.9 ms**，而零阶一步要换 **4 次**（dirs2 × ±ε）⇒ **140 ms/步**，
        占整步 340 ms 的 41%（4 次前向只占 165 ms）。这 35 ms 全是 372 次
        `from_numpy + to(device,dtype) + copy_` 的小传输开销，与参数量无关。

        换成「一次 H2D（10.8 MB fp32）→ 卡上 cast → `_foreach_copy_` 铺回 372 个参数」后
        只剩设备内小拷贝，且数值逐位不变（逐元素 cast，与逐张量 cast 同）。
        计划只在 `layers` / 挂点集合变化时重建一次。
        """
        torch = self._eng._torch
        params, views, keys, shapes = [], [], [], []
        total = 0
        for l, projs in theta.items():
            for w, (a, b) in projs.items():
                mods = self._pair(l, w, layout)
                if mods is None:
                    continue
                mod_a, mod_b = mods
                for arr, mod, other in ((a, mod_a, mod_b), (b, mod_b, mod_a)):
                    if tuple(mod.shape) != tuple(np.shape(arr)):
                        raise SystemExit(
                            f"层 {l} 挂点 {w}：θ 的 A {tuple(np.shape(a))} / B {tuple(np.shape(b))} 与模块的 "
                            f"A {tuple(mod_a.shape)} / B {tuple(mod_b.shape)} 不一致（rank 换了？）")
                    params.append(mod)
                    shapes.append(tuple(np.shape(arr)))
                    total += int(np.size(arr))
                keys.append((l, str(w)))
        flat = torch.empty(total, device=dev, dtype=dt)
        o = 0
        for sh in shapes:
            n = int(np.prod(sh)) if sh else 1
            views.append(flat.narrow(0, o, n).view(sh))
            o += n
        return {"sig": list(sig), "keys": keys, "params": params, "views": views,
                "flat": flat, "src": [None] * (2 * len(keys)), "checked": not params}

    def _pair(self, layer: int, proj: str, layout: dict):
        key = (int(layer), str(proj))
        if key in self._mods:
            return self._mods[key]
        for name, mod in self.model.named_modules():
            if not _is_lora(mod):
                continue
            m = __import__("re").search(r"(?:^|\.)layers\.(\d+)\.(.+)$", name)
            if m and int(m.group(1)) == key[0] and m.group(2) == key[1]:
                self._mods[key] = (mod.A, mod.B)
                return self._mods[key]
        self._mods[key] = None            # 缓存未命中，别每次重扫
        return None

    # ---------------------------------------------------------------- SCORE
    def score_batch(self, seqs: list[list[int]]) -> list[np.ndarray]:
        """一批序列一次前向，返回逐行 logp（口径与 `score` 逐位一致）。

        为什么值得单独写（2026-12-03）：`--batch-rows N` 在引擎后端是 **N 次 SCORE**，
        零阶一步的方差虽然降 1/√N，代价也是 N 倍前向 —— 只能算「花钱买精度」。
        torch 后端没有这个约束：N 条 51 token 的序列可以拼成一次前向（右侧 padding +
        attention_mask），显存与算力都按 token 数增长，而 N=21 全量也只相当于一条
        1071 token 的序列。同一份梯度估计的方差降 √21 ≈ 4.6×，成本只涨 2–3×。

        只有训练用得到它：评测仍走逐条 `gen`（贪心 decode 的口径不能变）。
        行内切片用**该行自己的长度**，padding 位置不进结果。
        """
        torch = self._eng._torch
        seqs = [[int(x) for x in s] for s in seqs]
        if not seqs:
            return []
        dev = next(self.model.parameters()).device
        L = max(len(s) for s in seqs)
        if L < 2:
            return [np.zeros(0, dtype=np.float32) for _ in seqs]
        ids = torch.zeros((len(seqs), L), dtype=torch.long, device=dev)
        am = torch.zeros((len(seqs), L), dtype=torch.long, device=dev)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.as_tensor(s, dtype=torch.long, device=dev)
            am[i, :len(s)] = 1
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model(input_ids=ids, attention_mask=am, use_cache=False)
            logits = out.logits
            if logits.shape[0] != len(seqs) or logits.shape[1] != L:
                raise SystemExit(f"score_batch: logits {tuple(logits.shape)} 与 "
                                 f"({len(seqs)}, {L}) 对不上")
            res = []
            for i, s in enumerate(seqs):
                if len(s) < 2:
                    res.append(np.zeros(0, dtype=np.float32))
                    continue
                li = logits[i, :len(s)]
                tgt = torch.as_tensor(s[1:], dtype=torch.long, device=dev)
                parts = []
                for j in range(0, len(s) - 1, 1024):
                    chunk = li[j:j + 1024].float()
                    lsm = torch.log_softmax(chunk, dim=-1)
                    parts.append(lsm.gather(1, tgt[j:j + 1024, None]).squeeze(1))
                res.append(torch.cat(parts).cpu().numpy().astype(np.float32, copy=False))
        ms = (time.perf_counter() - t0) * 1000.0
        self.wall_s += ms / 1000.0
        self.n_batch_calls = getattr(self, "n_batch_calls", 0) + 1
        return res

    def score(self, seq: list[int], keep=None) -> tuple[np.ndarray, float]:
        """逐位置 logp，口径与引擎 SCORE 相同：`SL[t] = log p(ids[t+1])`，回 n−1 个值。

        `keep` 被忽略（见模块 docstring）：全算与「只算选中行」在 loss 上逐位相同。
        返回值刻意是 float32 numpy 数组 —— `answer_seg` 直接对它做切片与掩码。
        """
        torch = self._eng._torch
        ids = [int(x) for x in seq]
        if len(ids) < 2:
            return np.zeros(0, dtype=np.float32), 0.0
        dev = next(self.model.parameters()).device
        t = torch.tensor([ids], device=dev, dtype=torch.long)
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model(input_ids=t, use_cache=False)
            logits = out.logits
            if logits.shape[0] != 1 or logits.shape[1] != len(ids):
                raise SystemExit(f"模型返回的 logits 形状 {tuple(logits.shape)} 与输入 {len(ids)} "
                                 "对不上：SCORE 需要每个位置的全词表 logits（不要传 logits_to_keep）")
            tgt = t[0, 1:]
            # 分块 log_softmax：一次算 8192×151k 的 fp32 是 4.6 GB，分块后峰值只与块高有关。
            # 数值上与一次算相同（log_softmax 逐行独立，不做跨行归约）。
            parts = []
            for i in range(0, len(ids) - 1, 1024):
                chunk = logits[0, i:i + 1024].float()
                lsm = torch.log_softmax(chunk, dim=-1)
                parts.append(lsm.gather(1, tgt[i:i + 1024, None]).squeeze(1))
            slp = torch.cat(parts).cpu().numpy().astype(np.float32, copy=False)
        ms = (time.perf_counter() - t0) * 1000.0
        self.wall_s += ms / 1000.0
        return slp, ms
