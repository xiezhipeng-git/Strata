"""模型绑定层：训练器只认这张契约，每个模型家族各实现一份。

为什么要有这层（2026-12-02）：

`backward/sft.py` 里真正和模型家族绑定的只有五件事 —— 权重怎么载入、hidden 怎么拿、
LoRA 往哪挂、adapter 怎么存、adapter 怎么回写引擎。其余（数据编码、loss 组装、
keep-best、能力门、课程续训、日志与 run_meta）一行模型假设都没有，`objectives.py`
更是纯数学。把这五件事从训练器里挪出来，"再加一个模型"就只是再加一个 backend，
而不是再抄一份训练脚本 —— 这是 RSI 那条路的地基：算法要能对**任何**被试跑同一套判据。

三层的边界（改动时按这条线判断该放哪）：

    算法       objectives.py / dpo.py / update_rules.py / algos.py   零模型假设
    训练器     backward/sft.py / grpo.py                            只认本文件的 ModelHandle
    绑定       本文件 + loader*.py / lora*.py / nf4*.py             每个家族一份，可增不改上面两层

## backend 一览

| kind       | 权重来源                    | 引擎 arch      | 可回写引擎 adapter |
|------------|-----------------------------|----------------|--------------------|
| `qwen4exp` | GGUF + NF4 专家 pack        | `qwen4exp`     | 是                 |
| `moefam`   | HF safetensors（qwen3.5-moe）| `qwen35moe`    | 是                 |
| `hf`       | 任意 `AutoModelForCausalLM` | 无             | **否**             |

`hf` 是「通用被试」：0.8B 这类小模型用它，训练/loss/判分全部与 35B 同一份代码，
但 adapter 没有引擎几何（`lora_to_gguf` 的形状是从**基座 GGUF** 的 metadata 量出来的），
所以 `--gen-engine` 必须报错而不是静默换一张错的表。

## ModelHandle 契约（训练器只用这些）

    model / body / head / tok / device      body(x).last_hidden_state + head(h) 就是 logits
    inject(...)                             挂载点 → (模块数, 可训统计)
    load_adapter(path) / save_adapter(path)  课程续训与落盘（键名 lora_state_dict 约定）
    state_dict()                            当前可训参数 → 导出/快照用
    prepare_backward(ckpt=...)              use_cache / freeze / 梯度检查点 / 专家重取
    mem_breakdown()                         显存分解（专家与其余分开报）
    export_engine_adapter(...)              回写引擎 GGUF（hf 后端明确拒绝）
"""

from __future__ import annotations

# --- path bootstrap: 本文件在 training/ 顶层，和 objectives.py 同一层 ---
import pathlib as _p
import sys as _s

_TRAINING = _p.Path(__file__).resolve().parent
for _d in (_TRAINING, _TRAINING / "backward"):
    if str(_d) not in _s.path:
        _s.path.insert(0, str(_d))

import json
import os
import time

import torch
import torch.nn as nn

import lora as _lora          # training/lora.py：注入 / 冻结 / 存取（与家族无关）
from common.lora import ENGINE_TARGETS

KINDS = ("qwen4exp", "moefam", "hf")

# 引擎 `general.architecture` 的取值（`include/strata/artifact/model_family.hpp` 只认这两支）。
# adapter GGUF 里写的 arch 必须与基座**逐字相同**，否则引擎拒载 —— 所以 arch 由 backend 给，
# 不是由命令行给：训练时用了哪份权重，导出就该是哪个 arch。
ENGINE_ARCH = {"qwen4exp": "qwen4exp", "moefam": "qwen35moe", "hf": None}

# `hf` 后端的默认挂载点：标准注意力 + 标准 MLP 的叶子名。引擎那套 10 个投影（ENGINE_HOOKS）
# 里有 3 个叫 `shared_expert.*`、3 个叫 `linear_attn.*`，稠密模型一个都匹配不上 —— 所以
# "hf 也用 DEFAULT_TARGETS" 会静默只挂 q/k/v/o 四个，MLP 一个不挂。`auto_targets` 就是为了
# 不让这件事发生。
_HF_STD_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj",
                   "gate_proj", "up_proj", "down_proj")


def text_body(model: nn.Module) -> nn.Module:
    """拿到输出 hidden_states 的子模块：35B 是 model.model.language_model，普通文本模型是 model.model。

    多模态外壳（Qwen3.5-MoE 的 `model.model` 是 language_model 的父级）必须先剥掉，
    否则 `last_hidden_state` 根本不在返回对象上。
    """
    inner = getattr(model, "model", None)
    if inner is None:
        return model
    return getattr(inner, "language_model", inner)


def lm_head_of(model: nn.Module) -> nn.Module:
    head = getattr(model, "lm_head", None)
    if head is None:
        head = model.get_output_embeddings()
    if head is None:
        raise SystemExit(f"{type(model).__name__}: 找不到输出头（没有 .lm_head，"
                         f"get_output_embeddings() 也返回 None）—— 不能当语言模型训")
    return head


def auto_targets(model: nn.Module) -> tuple[str, ...]:
    """按模型里**实际存在**的 Linear 叶子名给一套挂载点（`hf` 后端的默认值）。

    优先标准七件套；一个都没有（非 Llama 系的命名）就退回"所有 Linear 叶子名"，
    但仍排除输出头 —— 挂到 lm_head 上不是 LoRA，是把词表输出整个改写。

    混合架构要额外补：Qwen3.5 这类"线性注意力 + 全注意力"的模型，18 层只有
    `in_proj_qkv/z/b/a` + `out_proj`，全注意力投影只出现在 6 层。只按七件套命中
    会让 3/4 的层一个 adapter 都没有，而日志里"96 个模块"看起来完全正常 ——
    必须按**实际存在的非标准投影**补进挂载点，不能靠名字猜。
    """
    leaves: set[str] = set()
    for name, m in model.named_modules():
        if not isinstance(m, nn.Linear):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf == "lm_head":
            continue
        leaves.add(leaf)
    if not leaves:
        raise SystemExit("auto_targets: 模型里一个 nn.Linear 都没有？绑定失败的典型症状")
    hit = tuple(t for t in _HF_STD_TARGETS if t in leaves)
    extra = {t for t in leaves
             if t.startswith("in_proj") or t in ("out_proj", "qkv_proj", "gate_up_proj",
                                                 "fc1", "fc2")}
    if extra:
        # 有非标准投影 ⇒ 标准名字覆盖不全，两边取并集（不取全部，免得挂上 lm_head 之外的杂项）
        return tuple(sorted(set(hit) | extra))
    return hit if hit else tuple(sorted(leaves))


def read_config(model_dir: str) -> dict:
    p = os.path.join(model_dir, "config.json")
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except OSError as e:
        raise SystemExit(f"{model_dir}: 读不到 config.json（{e}）—— 不是 HF 权重目录；"
                         f"GGUF 请用 --gguf + --pack") from e


def gguf_arch(path: str) -> str:
    """读 GGUF 头里的 `general.architecture`（只解析头部，不读张量数据）。

    这不是"顺便校验"：训练脚本必须知道自己在训哪一支，因为
      * adapter 的 arch 必须与基座逐字相同（引擎拒载不等价的东西）；
      * qwen35moe 目前**没有** GGUF 训练加载器，被当成 qwen4exp 会在几百个键上找不到张量，
        报错点离原因很远。
    """
    _repo = _TRAINING.parent
    for d in (_repo / "terminal" / "tools", _repo / "tools"):
        if d.is_dir() and str(d) not in _s.path:
            _s.path.insert(0, str(d))
    from gguf_reader import GGUFFile

    f = GGUFFile(path)
    return str(f.metadata.get("general.architecture") or "")


def detect_kind(*, model_dir: str = "", gguf=None) -> str:
    """按权重形态判断家族。**只在 auto 下用**；显式 `--backend` 永远优先。

    判据取 `model_type` / `general.architecture` 而不是名字：改名（Swift / Coder / 各家量化版）
    不影响，而这两个字段就是 transformers 与引擎各自用来选代码的那个字段。
    """
    if gguf:
        first = gguf[0] if isinstance(gguf, (list, tuple)) else gguf
        try:
            arch = gguf_arch(first)
        except (OSError, ValueError) as e:
            # 文件读不到就按历史行为当 qwen4exp（auto 不该在"路径写错"这件事上抢报错），
            # 真正的载入会给出更具体的错误。
            return "qwen4exp"
        if arch == "qwen4exp":
            return "qwen4exp"
        if arch == "qwen35moe":
            raise SystemExit(
                f"{os.path.basename(str(first))}: 这是 qwen35moe（Qwen3.6-35B-A3B）的 GGUF，"
                f"而训练侧目前只有它的 **HF safetensors** 路径（backend moefam，流式 4bit）。\n"
                f"  GGUF 训练加载器只做了 qwen4exp 一支。要训这一支，先备一份同源 HF safetensors "
                f"（config.json + *.safetensors），再用 --model <dir> --backend moefam。")
        raise SystemExit(
            f"{os.path.basename(str(first))}: 引擎/训练都不认识 general.architecture={arch!r}；"
            f"目前只有 qwen4exp（GGUF）与 qwen35moe（HF safetensors）两支。")
    if not model_dir:
        raise SystemExit("bind: 需要 --model <HF 目录> 或 --gguf + --pack")
    cfg = read_config(model_dir)
    mt = str(cfg.get("model_type") or "")
    if mt == "qwen3_5_moe":
        return "moefam"
    return "hf"


class ModelHandle:
    """训练器对着它写，不再对着任何具体家族写。"""

    def __init__(self, kind: str, model: nn.Module, *, experts: dict | None = None,
                 tok=None, device=None, meta: dict | None = None, source: str = ""):
        if kind not in KINDS:
            raise SystemExit(f"bind: 未知 backend {kind!r}（可选 {', '.join(KINDS)}）")
        self.kind = kind
        self.model = model
        self.experts = experts or {}
        self.body = text_body(model)
        self.head = lm_head_of(model)
        self.tok = tok
        self.meta = meta or {}
        self.source = source
        self.device = device if device is not None else next(model.parameters()).device
        self.load_secs = 0.0
        self.targets: tuple[str, ...] = ()

    # ---------------------------------------------------------------- 元信息

    @property
    def engine_arch(self) -> str | None:
        return ENGINE_ARCH[self.kind]

    @property
    def supports_engine_adapter(self) -> bool:
        return self.engine_arch is not None

    def describe(self) -> str:
        n_param = sum(p.numel() for p in self.model.parameters())
        return (f"backend {self.kind} ← {self.source}  arch {self.engine_arch or '(none)'}  "
                f"{n_param / 1e9:.2f}B params  load {self.load_secs:.0f}s")

    # ---------------------------------------------------------------- 训练器接口

    def resolve_targets(self, targets) -> tuple[str, ...]:
        """`auto` / 空 → 按 backend 给默认值；显式列表原样用（点了名就照做，不猜）。"""
        if targets in (None, "", "auto"):
            return ENGINE_TARGETS if self.kind in ("qwen4exp", "moefam") else auto_targets(self.model)
        if isinstance(targets, str):
            return tuple(t for t in targets.split(",") if t)
        return tuple(targets)

    def inject(self, *, targets=None, rank: int = 16, alpha: int = 32.0, seed: int = 0,
               lora_method: str = "lora", theta_d: int = 256, proj_seed: int = 42,
               init_bound: float = 0.02) -> tuple[int, dict]:
        """挂 LoRA（或 UniLoRA）。返回 (模块数, 可训统计)。"""
        tg = self.resolve_targets(targets)
        if lora_method == "unilora":
            import unilora     # backward/unilora.py：挂载点不全是 nn.Linear，故不走 lora.py

            n = unilora.inject_unilora(self.model, targets=tg, r=rank, theta_d_length=theta_d,
                                       proj_seed=proj_seed, init_bound=init_bound)
            s = unilora.trainable_summary(self.model)
        else:
            n = _lora.inject_lora(self.model, targets=tg, r=rank, alpha=alpha,
                                  seed=seed)   # A 的初始化归 seed 管 ⇒ 同 seed 同初始 adapter
            s = _lora.trainable_summary(self.model)
        self.targets = tg
        return n, s

    def freeze(self) -> None:
        """冻结基座。**必须在 inject 之前**：inject 出来的 A/B 默认 requires_grad=True，
        先 inject 再冻结会把 adapter 一起冻掉，然后训练"成功"了 0 步什么也没学。"""
        cfg = getattr(self.model, "config", None)
        if cfg is not None:      # 外壳类模型不一定挂 config；没有就不设，别在这里炸
            cfg.use_cache = False
        _lora.freeze_all(self.model)

    def after_inject(self, *, ckpt: bool = False) -> None:
        """注入之后的固定动作：梯度检查点 / 专家重取。"""
        if ckpt:
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            lm = getattr(getattr(self.model, "model", None), "language_model", None)
            if lm is not None:
                lm.gradient_checkpointing = True
        elif self.kind == "qwen4exp":
            # no-ckpt 反传：ctx 不再钉专家权重（~61 GiB @ T=2048 就是它），backward 按专家 id
            # 从 tiered pack 现取。代价是每专家 backward 多一次 2.49 MiB H2D。
            os.environ["STRATA_EXPERT_REFETCH"] = "1"

    def load_adapter(self, path: str) -> int:
        return _lora.load_lora_state(self.model, path)

    def state_dict(self, *, lora_method: str = "lora") -> dict:
        """A/B 两张（或 UniLoRA 物化后的 A/B），键名与 `lora.py` 约定一致。"""
        if lora_method == "unilora":
            import unilora

            return unilora.materialize_ab(self.model)
        return {k: v.detach().cpu() for k, v in self.model.state_dict().items()
                if k.endswith(".A") or k.endswith(".B")}

    def save_adapter(self, path: str, *, lora_method: str = "lora",
                     theta_d: int = 256, proj_seed: int = 42,
                     init_bound: float = 0.02) -> dict:
        """落盘。UniLoRA 额外存一份"重建共享向量所需"的 sidecar（`<path>.unilora.pt`）。"""
        sd = self.state_dict(lora_method=lora_method)
        if lora_method == "unilora":
            import unilora

            ck = unilora.unilora_ckpt(self.model, proj_seed=proj_seed, theta_d_length=theta_d,
                                      init_bound=init_bound)
            torch.save(ck, path + ".unilora.pt")
        torch.save(sd, path)
        # nonzero：启动那一刻 B 全零是正常的（B=0 起步），末步还全零说明一个参数都没学到 —— 
        # 这一条只能靠数张量看出来，loss 曲线看不出来。所以随返回值一起报。
        nz = sum(1 for v in sd.values() if float(v.abs().max()) > 0)
        return {"path": path, "tensors": len(sd), "nonzero": nz}

    def mem_breakdown(self) -> dict[str, float]:
        expert_bytes = sum(q.nbytes() for q in self.experts.values()) if self.experts else 0
        param_bytes = sum(p.numel() * p.element_size() for p in self.model.parameters())
        return {"experts_gib": expert_bytes / 2**30,
                "other_gib": param_bytes / 2**30,
                "total_gib": (expert_bytes + param_bytes) / 2**30}

    def export_engine_adapter(self, params: dict, path: str, *, alpha: float = 32.0,
                              keep_zero_b: bool = False) -> dict:
        """可训参数 → 引擎能 `LORA <file>` 换的 adapter GGUF。

        `hf` 后端**明确拒绝**：`lora_to_gguf` 的每层形状是从基座 GGUF 的 tensor 量的
        （`training/lora.read_geometry`），普通 HF 权重没有那份几何，硬写出来的表引擎拒载 ——
        与其让 `--gen-engine` 悄悄评个错模型，不如在这里停住。
        """
        if not self.supports_engine_adapter:
            raise SystemExit(
                f"backend {self.kind!r} 没有引擎 adapter：adapter 的投影形状是从**基座 GGUF** 量的，"
                f"普通 HF 权重没有这份几何。\n"
                f"  改用 torch 生成（去掉 --gen-engine，默认就是它），或者换有 GGUF 的家族。")
        import lora_to_gguf

        return lora_to_gguf.write_adapter(
            {k: v.detach().float().cpu() for k, v in params.items()},
            path, alpha=alpha, arch=self.engine_arch, keep_zero_b=keep_zero_b)


def bind(kind: str = "auto", *, model_dir: str = "", gguf=None, pack: str = "",
         device=None, dtype=torch.bfloat16, tok=None, log=print) -> ModelHandle:
    """把权重变成 ModelHandle。kind="auto" 时按权重形态判家族。"""
    if not (model_dir or gguf):
        raise SystemExit("bind: 需要 --model <HF 目录> 或 --gguf + --pack")
    if kind in (None, "", "auto"):
        kind = detect_kind(model_dir=model_dir, gguf=gguf)
    if kind not in KINDS:
        raise SystemExit(f"bind: 未知 backend {kind!r}（可选 auto, {', '.join(KINDS)}）")

    t0 = time.time()
    if kind == "qwen4exp":
        if not gguf or not pack:
            raise SystemExit("backend qwen4exp 需要 --gguf + --pack（loader_qwen4.py convert 产物）")
        from loader_qwen4 import load_model

        model, meta = load_model(gguf, pack)
        device = device or torch.device("cuda")
        import platform_check

        platform_check.warn_if_gdn_fell_back(log=log)
        h = ModelHandle("qwen4exp", model, tok=tok, device=torch.device(device),
                        meta=meta, source=",".join(os.path.basename(g) for g in gguf))
    elif kind == "moefam":
        from loader import build_skeleton, materialize, stream_load

        device = device or torch.device("cuda")
        model, experts = build_skeleton(model_dir)
        materialize(model, experts, device, dtype)
        stream_load(model, experts, model_dir, device)
        h = ModelHandle("moefam", model, experts=experts, tok=tok,
                        device=torch.device(device), source=model_dir)
    else:   # hf
        from transformers import AutoModelForCausalLM

        dev = str(device or "cuda")
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype,
                                                     device_map={"": dev})
        h = ModelHandle("hf", model, tok=tok, device=torch.device(dev), source=model_dir)

    h.load_secs = time.time() - t0
    # 必须显式 train()：HF 的 checkpoint 分支条件是 `self.gradient_checkpointing and self.training`，
    # load_model 里 model.eval() 过；不切回则逐层 checkpoint 不生效，流式专家解出的权重会全部
    # 滞留在 autograd 图里（125B 实测 OOM 84GB）。
    h.model.train()
    log(h.describe())
    return h
