"""训练回环里的「评测与记录」—— 判据展示的唯一落点。

为什么不在 `mezo.py`：`EngineMezo.run()` 是**引擎侧训练宿主**（θ 生命周期、batch 采样、
步长调度、断点存盘、早停）。判据是另一回事。历史上每加一个指标（`success` → `graded`
→ 第三方评审）都要回宿主里改打印和 `MetricSink` 调用，于是每换一次尺子 `mezo.py` 就要动
一次 —— 那不是 MeZO 算法在变，是「报告」这件事没有自己的位置。

这里把三件事收在一处：

  取数   probe 的 `logp(word|prompt)` / `answer_ce` / 一段贪心生成；`--success-data` 的行
  判定   交给 `bench/`（`_eval_hard.success_eval` → `identity_score`），本文件不写判据
  输出   stdout 一行 + `MetricSink` 一条事件

不做的事：**不碰 θ、不碰 batch、不决定何时评测**（那是宿主的调度），也不在引擎上传
任何新端点。宿主侧只剩一行 `report.eval_step(self, ...)`。
"""

from __future__ import annotations

import time


def think_guard(trainer, step: int | None = None, rnd: int | None = None) -> int:
    """think_on 探针的复读**剂量**读数 —— 铁律「尽量不影响思考」的训练内 gate。

    用 `trainer.render`（think_on 渲染，与 `eval_step` 的 think_on 通道同一来源）对
    `--probe` 生成 `--think-guard-budget` token，剂量 = `evalgen.loop_count`。**必须在
    `eval_step` 之后调用**（θ 已 swap 到当前步权重，这里不再动 θ）。返回值 ≥
    `--think-guard-loop` 时调用方应停训（reason=think-guard）——历史教训：2026-11-28
    的有效臂 think_on loop 全部 0→5–7，且都是训练完人工扫 ckpt 才发现，guard 把发现
    时刻搬进回环。
    """
    from common import evalgen

    args, eng, tok, render = trainer.args, trainer.eng, trainer.tok, trainer.eval_render
    budget = int(getattr(args, "think_guard_budget", 0) or 0)
    if budget <= 0 or not getattr(eng, "supports_gen", True):
        return 0                      # 关闭或在线 transport（无按 ids 生成端点）
    on_render = getattr(trainer, "render", None) or render
    out_ids, _ = eng.gen(tok.encode(on_render(args.probe), parse_special=True), budget)
    text = tok.decode(out_ids) if hasattr(tok, "decode") else ""
    n = evalgen.loop_count(text)
    print(f"  think-guard: loop {n}（阈值 {args.think_guard_loop}）  {text[:120]!r}",
          flush=True)
    trainer.sink.eval(round=rnd, step=step, tag="think_guard", lp=None, ce=None,
                      gen=text[:200] if text else None)
    return n


def eval_step(trainer, succ_rows, t_train0: float, step: int | None = None,
              rnd: int | None = None, path: str | None = None,
              theta: dict | None = None) -> None:
    """一次回环内评测：probe 读数 + 可选 success/graded 判分 → 打印 + 发指标。

    `trainer` 只按用到的属性鸭子取：`args` `eng` `tok` `eval_render` `theta`
    `final_path` `swap` `answer_ce()` `lp0` `ce0` `sink`；判据相关的是
    `graded_slots`（由宿主从 `identity_score.slots_from_triples` 抽好后挂上）。

    `path` / `theta`：这次评哪组权重、写到哪里（默认 `trainer.theta` →
    `trainer.final_path`）。`--theta-avg` 要评平均后的 θ̄，而 `final.gguf` 必须留着 θ_T
    —— 两者是同一轨迹上的两个点，覆盖掉就再也比不了。θ 走参数传，不改 `trainer.theta`：
    后者是 `swap()` 补齐未训层时的基准，换成只含被训层的 θ̄ 会让它 KeyError。
    """
    from common.encode import name_logprob
    from common import evalgen

    args, eng, tok, render = trainer.args, trainer.eng, trainer.tok, trainer.eval_render
    trainer.swap(theta if theta is not None else trainer.theta,
                 path or trainer.final_path)
    lp_now = name_logprob(eng, tok, render, args.probe, args.word)
    ce_now = trainer.answer_ce()
    text = ""
    gen_budget = int(getattr(args, "probe_max_new", 0) or 0)   # 0 = 历史值 64
    if getattr(eng, "supports_gen", True):      # 在线 transport 没有按 ids 生成的端点
        out_ids, _ = eng.gen(tok.encode(render(args.probe), parse_special=True), gen_budget or 64)
        text = tok.decode(out_ids) if hasattr(tok, "decode") else ""
    msg = f"  eval: logp({args.word!r}|probe) {trainer.lp0:.3f} -> {lp_now:.3f}"
    if ce_now is not None:
        msg += f"; ce {trainer.ce0:.4f} -> {ce_now:.4f} nats/tok"
    # DPO 的直接判据：训练目标的 margin 有没有涨。只看 ce 会把两件相反的事混成一件 ——
    # margin 涨而 ce 也涨是可能的（chosen 那侧的 logp 被抬高，但金标串里的其他位置被扰动），
    # 2026-11-16 那次 DPO 就是「ce 0.30→0.89、margin 未知」，只能靠猜。
    margin_stats = getattr(trainer, "margin_stats", None)
    if margin_stats is not None:
        m, frac = margin_stats()
        msg += f"; margin {m:+.3f}（{frac:.0%} 对为正）"
    msg += (f"; gen: {text[:160]!r}" if text else "")
    print(msg, flush=True)
    # 给在线预检留读数（mezo 的 --preflight-abort 用）：Δlogp = lp_now − lp0，步号取本次评测。
    # 只挂属性、不改任何已有行为；没有预检的调用方读不到也无害。
    try:
        trainer._probe_readings = list(getattr(trainer, "_probe_readings", [])) + [
            (int(step or 0) + 1, float(lp_now) - float(trainer.lp0))]
    except Exception:
        pass
    trainer.sink.eval(round=rnd, step=step, tag="probe", lp=lp_now, ce=ce_now,
                      lp0=trainer.lp0, ce0=trainer.ce0, gen=text[:200] if text else None)
    if succ_rows is None:
        return

    # 通道：训练目标是哪条通道由 `--think-targets` 定（`eval_render` 就是它）。`--success-channels
    # both` 再把另一条通道也量一遍 —— 训的是 off 通道而只在 on 通道翻口（或反过来）是两种
    # 不同的结果，只量一条就看不见（口径见 `common/evalgen.py`）。
    train_ch = evalgen.channel_of(render)
    renders = {"think_off": getattr(trainer, "render_off", None) or render,
               "think_on": getattr(trainer, "render", None) or render}
    both = str(getattr(args, "success_channels", "train") or "train") == "both"
    order = ([c for c in evalgen.CHANNELS if c != train_ch] + [train_ch]) if both else [train_ch]
    for ch in order:
        if ch != train_ch and renders[ch] is render:
            continue          # 模板本身不留 <think>：两条通道是同一个渲染器，不重复量
        _success_channel(trainer, eng, tok, renders[ch], ch, succ_rows, args, t_train0, step, rnd,
                         train_ch)


def _success_channel(trainer, eng, tok, render, ch, succ_rows, args, t_train0, step, rnd, train_ch):
    """一条通道上的 success 读数。训练通道那一行保持历史格式（`  success:`）并照旧发
    `tag="success"` 事件；    另一条通道前缀带通道名、`tag="success_<通道>"`，不混进旧曲线。"""
    from _eval_hard import success_eval

    is_train = ch == train_ch
    ok, total, detail = success_eval(eng, tok, render, succ_rows, args.success_max_new,
                                     slots=getattr(trainer, "graded_slots", None) if is_train else None,
                                     max_context=int(getattr(args, "max_context", 0) or 0))
    line = f"  success: {ok}/{total} ({100.0 * ok / max(total, 1):.0f}%)" if is_train \
        else f"  success[{ch}]: {ok}/{total} ({100.0 * ok / max(total, 1):.0f}%)"
    # clean = 内容对 **且** 干净收尾：复读垃圾只满足前者（2026-11-16 用户抓出的判据漏洞）。
    n_clean = detail.get("ok_clean")
    if n_clean is not None:
        line += f"  clean {n_clean}/{total}"
    # 判分只看答案段：目标只在 think 里出现的单列出来 —— 那是「想过没说」，不是答对
    n_think = detail.get("think_only") or 0
    if n_think:
        line += f"  think-only {n_think}"
    n_stale = detail.get("stale_author") or 0
    if n_stale:
        line += f"  stale {n_stale}"
    # 收尾原因：`stop` = 模型自己写了回合结束，`length` = 撞满预算硬停。撞满就是自环复读的
    # 直接签名（训练目标里没有 eos 时 100% 是 length），而只看 ok/total 完全分不出来。
    fin = detail.get("finish")
    if fin:
        done = fin.get("stop", 0)
        line += f"  stop {done}/{total}"
        rest = {k: v for k, v in fin.items() if k != "stop"}
        if rest:
            line += " (" + " ".join(f"{k or '?'} {v}" for k, v in sorted(rest.items())) + ")"
    if is_train:
        g = detail.get("graded_summary")
        if g:
            line += (f"  graded: progress {g['progress']:.3f}  "
                     f"core {g['core_hits']}/{g['n']}  aux {g['aux_hits']}/{g['aux_total']}")
            if g["think_only"]:
                line += f"  (think-only {g['think_only']})"
    print(f"{line}  [t+{time.time() - t_train0:.0f} s]", flush=True)
    trainer.sink.eval(round=rnd, step=step, tag="success" if is_train else f"success_{ch}",
                      ok=ok, total=total, clean=n_clean, think_only=n_think,
                      wall_s=detail.get("wall_s"), rows=detail.get("rows"))
