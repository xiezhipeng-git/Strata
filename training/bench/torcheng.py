"""Torch 生成后端：给统一考场补上「不经引擎」的那条路。

为什么需要它（2026-12-03）：统一考场原先只有引擎 GEN 一条 decode 路径，于是
`bind.py` 里 `hf` 后端的产物（0.8B 这类小模型、任意 AutoModelForCausalLM）根本走不进
同一把尺子 —— 训练代码与模型解耦了，评测没有。这个类把引擎 `gen(ids, n) -> (ids, ms)`
那一个方法照原样实现出来，`evalgen` / `success_eval` / `eval_sudoku` 一行不改就能用，
所以两条后端的判据、prompt、预算口径是**同一份代码**。

刻意不做的事：
  * 不导出 GGUF —— 这条路本来就不回引擎（`bind` 的 `hf` 后端没有 `arch`）；
  * 不做 batch / 投机解码 —— 贪心逐条，和引擎 GEN 的确定性语义对齐，读数才可比；
  * 不合并 LoRA 进基座 —— `LoRALinear` 已在 forward 里加 delta，合并会引入第二种数值路径。

确定性：`do_sample=False` + `torch.inference_mode()`。同一份权重、同一份 prompt，
两次跑出逐 token 一致（与引擎 `T=0` 口径一致）；跨后端仍会有数值差异（kernel 不同），
所以**不要拿 torch 的数去比引擎的数**，要在同一后端内比较。
"""

from __future__ import annotations

import time


class HFTok:
    """把 HF tokenizer 包成 `evalgen` 认的那三个口子（`encode` / `decode` / eos）。

    `evalgen.engine_text_gen` 调的是 `tok.encode(text, parse_special=True)` ——
    HF 的 `encode` 没有这个形参，直接传会 TypeError。语义要对齐的是「模板里的特殊标记
    当成 id 而不是字面文本」，HF 的 fast tokenizer 对 added tokens 本来就是这个行为，
    所以这里真正要做的只是 `add_special_tokens=False`（模板自己带 BOS/EOS 语义，
    再加一次就是双重 BOS —— 那是另一个 prompt，读数不可比）。
    """

    def __init__(self, tok):
        self.t = tok

    def encode(self, text: str, parse_special: bool = False) -> list[int]:
        return list(self.t(text, add_special_tokens=False)["input_ids"])

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return self.t.decode(list(ids), skip_special_tokens=skip_special_tokens)

    @property
    def eos_token_id(self):
        return getattr(self.t, "eos_token_id", None)

    @property
    def eos_token(self):
        return getattr(self.t, "eos_token", None)

    def __len__(self) -> int:
        return len(self.t)


def hf_renderers(model_dir: str, *, system: str = "", effort: str | None = None) -> tuple[HFTok, dict]:
    """小模型自己的 tokenizer + 两条通道的渲染器（用它自己的 chat template）。

    为什么不用 `evalgen.channel_renderers(pack)`：那读的是 37B pack 的模板，小模型的
    vocab 与 `im_start` 风格可能都不一样 —— prompt 一换，量的就不是同一道题。
    引擎那条路的模板来自 pack，torch 这条路的模板来自模型自己，这是两条后端唯一的
    口径差异，写进结果的 `protocol["template"]` 里。
    """
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    tpl = getattr(tok, "chat_template", None)
    if not tpl:
        raise SystemExit(f"{model_dir} 的 tokenizer 没有 chat_template：torch 后端无法渲染 "
                         "prompt（引擎模板来自 pack，这里不能用它，vocab 不同）")

    def mk(enable):
        def _render(q: str) -> str:
            msgs = ([{"role": "system", "content": system}] if system else []) + \
                   [{"role": "user", "content": q}]
            tries = []
            if enable is not None:
                tries.append({"enable_thinking": enable})
            if effort:
                tries.append({"reasoning_effort": effort})
            if enable is not None and effort:
                tries.append({"enable_thinking": enable, "reasoning_effort": effort})
            tries.append({})
            for kw in tries:
                try:
                    return tok.apply_chat_template(msgs, tokenize=False,
                                                   add_generation_prompt=True, **kw)
                except TypeError:
                    continue      # 模板不认这个变量 ⇒ 换下一组
            raise SystemExit("apply_chat_template 全部失败：模板与 (enable_thinking, "
                             "reasoning_effort) 都不兼容")
        return _render

    on = mk(None)          # 不传开关 = 模板默认（留思考段）
    off = mk(False)        # 空思考段
    return HFTok(tok), {"think_off": off, "think_on": on, "_same": on is off}


class TorchEng:
    """把 ModelHandle 包成引擎形状的最小后端。

    只实现评测用到的那几个属性：`gen` / `last_finish` / `lora` / `close`。
    """

    def __init__(self, handle, tok, *, max_context: int = 0, log=print):
        import torch  # 延迟 import：只跑引擎的路径不该被 torch 拖慢

        self._torch = torch
        self.handle = handle
        self.model = handle.model
        self.tok = tok
        self.max_context = int(max_context or 0)
        self.last_finish = ""
        self.calls = 0
        self.gen_tokens = 0
        self.wall_s = 0.0
        self.model.eval()
        # 生成不需要梯度，也不需要 KV 复用之外的任何状态
        self.model.config.use_cache = True
        self._eos = self._resolve_eos(tok)
        log(f"torch 后端：{handle.describe()}  eos={self._eos}  max_context={self.max_context}")

    # ------------------------------------------------------------------ 基本项
    @staticmethod
    def _resolve_eos(tok) -> int:
        for name in ("eos_token_id",):
            v = getattr(tok, name, None)
            if isinstance(v, int):
                return v
        eos = getattr(tok, "eos_token", None)
        if eos:
            try:
                return int(tok.convert_tokens_to_ids(eos))
            except Exception:
                pass
        return -1

    def _decode_one(self, ids: list[int]) -> str:
        try:
            return self.tok.decode(ids, skip_special_tokens=False)
        except TypeError:
            return self.tok.decode(ids)

    # ------------------------------------------------------------------ 生成
    def gen_batch(self, ids_list: list[list[int]], max_new: int
                  ) -> list[tuple[list[int], str]]:
        """同长批生成：一次前向推进 B 条贪心序列，返回 [(新 token, 停因)]。

        为什么要它（2026-12-03）：`sud4_24` 单条评测要 1363 s，而 24 条题面**逐字同长**
        （同一模板、同一空格数）—— 逐条 generate 把 0.8B 的批维完全浪费掉了。
        同长才批：**不做 padding**，也就不存在 pad 位对 KV / position 的扰动，
        批内每条与单条解码的输入逐位相同（唯一的差别是矩阵乘的批维，bf16 下
        偶有末位差异，改的是速度不是口径）。

        不同长时调用方必须先分组（`common/evalgen._gen_all` 就按 (len, room) 分的）。
        """
        torch = self._torch
        rooms = {int(max_new)}
        for ids in ids_list:
            rooms.add(self._room(len(ids), int(max_new)))
        if len({len(x) for x in ids_list}) != 1 or len(rooms) != 1:
            raise ValueError("gen_batch 只接受同长同预算的一批；不同长请先用 evalgen._gen_all 分组")
        room = int(max_new)
        if self.max_context:
            room = self._room(len(ids_list[0]), room)
        if room <= 0:
            return [([], "length") for _ in ids_list]
        dev = next(self.model.parameters()).device
        t = torch.tensor(ids_list, device=dev, dtype=torch.long)
        attn = torch.ones_like(t)
        t0 = time.time()
        with torch.inference_mode():
            out = self.model.generate(
                input_ids=t, attention_mask=attn, max_new_tokens=room,
                do_sample=False, num_beams=1, use_cache=True,
                pad_token_id=self._eos if self._eos >= 0 else 0,
                eos_token_id=self._eos if self._eos >= 0 else None,
            )
        ms = (time.time() - t0) * 1000.0
        L = t.shape[1]
        res: list[tuple[list[int], str]] = []
        for i in range(t.shape[0]):
            new = out[i, L:].tolist()
            fin = "stop" if (new and self._eos >= 0 and new[-1] == self._eos) else "length"
            if fin == "stop":
                new = new[:-1]
            self.gen_tokens += len(new)
            self.calls += 1
            res.append((new, fin))
        self.wall_s += ms / 1000.0
        self.last_finish = res[0][1] if res else ""
        return res

    def _room(self, plen: int, max_new: int) -> int:
        room = int(max_new)
        if self.max_context:
            room = min(room, max(1, self.max_context - int(plen) - 8))
        return room

    def gen(self, ids: list[int], max_new: int) -> tuple[list[int], float]:
        """贪心生成 `max_new` 以内，返回 (新 token, 毫秒)。语义对齐引擎 GEN：
        停因写进 `last_finish`（`stop` = 自己吐了 EOS，`length` = 撞预算）。"""
        torch = self._torch
        ids = list(ids)
        room = int(max_new)
        if self.max_context:
            room = min(room, max(1, self.max_context - len(ids) - 8))
        if room <= 0:
            self.last_finish = "length"
            return [], 0.0
        dev = next(self.model.parameters()).device
        t = torch.tensor([ids], device=dev, dtype=torch.long)
        attn = torch.ones_like(t)
        t0 = time.time()
        with torch.inference_mode():
            out = self.model.generate(
                input_ids=t, attention_mask=attn, max_new_tokens=room,
                do_sample=False, num_beams=1, use_cache=True,
                pad_token_id=self._eos if self._eos >= 0 else 0,
                eos_token_id=self._eos if self._eos >= 0 else None,
            )
        ms = (time.time() - t0) * 1000.0
        new = out[0, len(ids):].tolist()
        # generate 会在 EOS 处停下并把它写进序列；判分不该看到特殊符号
        self.last_finish = "stop" if (new and self._eos >= 0 and new[-1] == self._eos) else "length"
        if self.last_finish == "stop":
            new = new[:-1]
        self.calls += 1
        self.gen_tokens += len(new)
        self.wall_s += ms / 1000.0
        return new, ms

    # ------------------------------------------------------------------ adapter
    def lora(self, path: str) -> int:
        """换一条 adapter（严格键/形状校验，见 lora.load_lora_state）。"""
        n = self.handle.load_adapter(path)
        return n

    def zero(self) -> None:
        """回到基座：B=0（ΔW=0）。等价于引擎那条路的 `zero_g*.gguf`。"""
        torch = self._torch
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                if name.endswith(".B"):
                    p.zero_()

    def close(self) -> None:
        self.model = None
        try:
            self._torch.cuda.empty_cache()
        except Exception:
            pass
