# 训练算法与数据索引

<!-- complete-training-index:start -->
## 全部算法、训练方式与具体数据入口

本文件保留全部历史说明、表格和补测数据。原版说明从本索引后继续；新增批次在文件后半部。历史的模型标签、默认值、判分和性能结论仅适用于各自实验，不外推为当前保证；分类更正见[补充说明](#分类更正与多轮实测结果)。

**查阅入口**：[原版算法说明](#the-four-objectives-when-to-use-which) · [原版训练成本表](#short-sequences-identity-style-64-tokens) · [全部15格成绩/资源总表](#全组合覆盖与已有测量入口) · [十条路径同批详细成绩与资源](#有界调优补测有效保持时间与资源2026-12-12) · [第三批全部十臂](#第三批复合算术完整eos-k8失败与派生k4十臂实测) · [第二批与seed复验](#第二批八组真实数据十臂成绩资源与相近效果时间) · [身份训练/保持/资源](#08b同任务实测每个配置同时看资源学习保持与时间)。

下表逐行给出**实际训练样本、完整参数和原始成绩/资源**，不是只列“已测”。数据文件是本地实际文件；JSON结果保留完整回答与逐题判分。不同批次不共用分数，不把后续失败覆盖此前成功，也不把未测写成零。

| 训练目标 | 训练方式 | 实际输入训练数据 | 完整命令 / 超参数 | 逐题结果、训练时间与显存/RAM |
|---|---|---|---|---|
| SFT | MeZO | [26条完整答案](evidence/2026-12-11-algorithms/data_v3_complete4/sft_content.jsonl)；[26条短答案](evidence/2026-12-12-tuning/data/sft_concise.jsonl) | [第三批](evidence/2026-12-11-algorithms/runs_v3_complete4/mezo_sft/manifest.json)；[调优批](evidence/2026-12-12-tuning/runs/mezo_sft/manifest.json) | [第三批逐题](evidence/2026-12-11-algorithms/paired_algorithms_v3_complete4.json)；[调优逐题](evidence/2026-12-12-tuning/paired_selection.json)；[资源/计时审计](evidence/2026-12-12-tuning/verified.json) |
| SFT | 反向传播 | [26条完整答案](evidence/2026-12-11-algorithms/data_v3_complete4/sft_content.jsonl)；[26条短答案](evidence/2026-12-12-tuning/data/sft_concise.jsonl) | [第三批](evidence/2026-12-11-algorithms/runs_v3_complete4/backward_sft/manifest.json)；[调优批](evidence/2026-12-12-tuning/runs/backward_sft/manifest.json)；[520步长答案补测](evidence/2026-12-12-practical/runs/backward_sft_long520/manifest.json) | [第三批逐题](evidence/2026-12-11-algorithms/paired_algorithms_v3_complete4.json)；[调优逐题](evidence/2026-12-12-tuning/paired_selection.json)；[资源/计时审计](evidence/2026-12-12-tuning/verified.json)；[25/26选中点及26/26满分诊断](evidence/2026-12-12-practical/README.md) |
| SFT类内化 | BaseRSI式LoRA回归 | [I62问题](../.workbuddy/tmp/idrun/identity62_en.jsonl)；[null32约束](evidence/2026-12-11/data/null32.jsonl)；teacher entry见命令 | [rank16、FP32、两轮完整命令](evidence/2026-12-11/basersi_guard_r16_clean/manifest.json) | [配对生成](evidence/2026-12-11/paired_basersi.json)；[成绩/资源汇总](evidence/2026-12-11/summary.json)；[原始日志](evidence/2026-12-11/basersi_guard_r16_clean/stdout.log) |
| DPO | MeZO | [26对chosen/rejected](evidence/2026-12-11-algorithms/data_v3_complete4/dpo_content.jsonl) | [第三批](evidence/2026-12-11-algorithms/runs_v3_complete4/mezo_dpo/manifest.json)；[调优批](evidence/2026-12-12-tuning/runs/mezo_dpo/manifest.json) | [第三批逐题](evidence/2026-12-11-algorithms/paired_algorithms_v3_complete4.json)；[调优逐题](evidence/2026-12-12-tuning/paired_selection.json)；[资源/计时审计](evidence/2026-12-12-tuning/verified.json) |
| DPO | 反向传播 | [26对chosen/rejected](evidence/2026-12-11-algorithms/data_v3_complete4/dpo_content.jsonl) | [第三批](evidence/2026-12-11-algorithms/runs_v3_complete4/backward_dpo/manifest.json)；[调优批](evidence/2026-12-12-tuning/runs/backward_dpo/manifest.json)；[低学习率补测](evidence/2026-12-12-practical/runs/backward_dpo_lr5e7/manifest.json) | [第三批逐题](evidence/2026-12-11-algorithms/paired_algorithms_v3_complete4.json)；[调优逐题](evidence/2026-12-12-tuning/paired_selection.json)；[资源/计时审计](evidence/2026-12-12-tuning/verified.json)；[低学习率失败数据](evidence/2026-12-12-practical/verified.json) |
| DPO | BaseRSI | 当前回归器不消费DPO原目标；该格无直接训练数据，保留为不直接适用 | [独立内化实现与边界](basersi/__init__.py) | [teacher准入失败记录](evidence/2026-12-11-algorithms/harness_dev.json)；不挪用MeZO/反传成绩 |
| GRPO | MeZO | [26题/104条EOS完整轨迹与奖励](evidence/2026-12-11-algorithms/data_v3_complete4/rollouts_mixed.jsonl) | [第三批](evidence/2026-12-11-algorithms/runs_v3_complete4/mezo_grpo/manifest.json)；[调优批](evidence/2026-12-12-tuning/runs/mezo_grpo/manifest.json) | [第三批逐题](evidence/2026-12-11-algorithms/paired_algorithms_v3_complete4.json)；[调优逐题](evidence/2026-12-12-tuning/paired_selection.json)；[资源/计时审计](evidence/2026-12-12-tuning/verified.json) |
| GRPO | 反向传播 | [26题/104条EOS完整轨迹与奖励](evidence/2026-12-11-algorithms/data_v3_complete4/rollouts_mixed.jsonl) | [第三批](evidence/2026-12-11-algorithms/runs_v3_complete4/backward_grpo/manifest.json)；[调优批](evidence/2026-12-12-tuning/runs/backward_grpo/manifest.json) | [第三批逐题](evidence/2026-12-11-algorithms/paired_algorithms_v3_complete4.json)；[调优逐题](evidence/2026-12-12-tuning/paired_selection.json)；[资源/计时审计](evidence/2026-12-12-tuning/verified.json) |
| GRPO | BaseRSI | 当前回归器不消费GRPO原目标；该格无直接训练数据，保留为不直接适用 | [独立内化实现与边界](basersi/__init__.py) | [teacher准入失败记录](evidence/2026-12-11-algorithms/harness_dev.json)；不挪用MeZO/反传成绩 |
| GSPO | MeZO | [26题/104条EOS完整轨迹与奖励](evidence/2026-12-11-algorithms/data_v3_complete4/rollouts_mixed.jsonl) | [第三批](evidence/2026-12-11-algorithms/runs_v3_complete4/mezo_gspo/manifest.json)；[调优批](evidence/2026-12-12-tuning/runs/mezo_gspo/manifest.json) | [第三批逐题](evidence/2026-12-11-algorithms/paired_algorithms_v3_complete4.json)；[调优逐题](evidence/2026-12-12-tuning/paired_selection.json)；[资源/计时审计](evidence/2026-12-12-tuning/verified.json) |
| GSPO | 反向传播 | [26题/104条EOS完整轨迹与奖励](evidence/2026-12-11-algorithms/data_v3_complete4/rollouts_mixed.jsonl) | [第三批](evidence/2026-12-11-algorithms/runs_v3_complete4/backward_gspo/manifest.json)；[调优批](evidence/2026-12-12-tuning/runs/backward_gspo/manifest.json) | [第三批逐题](evidence/2026-12-11-algorithms/paired_algorithms_v3_complete4.json)；[调优逐题](evidence/2026-12-12-tuning/paired_selection.json)；[资源/计时审计](evidence/2026-12-12-tuning/verified.json) |
| GSPO | BaseRSI | 当前回归器不消费GSPO原目标；该格无直接训练数据，保留为不直接适用 | [独立内化实现与边界](basersi/__init__.py) | [teacher准入失败记录](evidence/2026-12-11-algorithms/harness_dev.json)；不挪用MeZO/反传成绩 |
| LUSPO | MeZO | [26题/104条EOS完整轨迹与奖励](evidence/2026-12-11-algorithms/data_v3_complete4/rollouts_mixed.jsonl) | [第三批](evidence/2026-12-11-algorithms/runs_v3_complete4/mezo_luspo/manifest.json)；[调优批](evidence/2026-12-12-tuning/runs/mezo_luspo/manifest.json) | [第三批逐题](evidence/2026-12-11-algorithms/paired_algorithms_v3_complete4.json)；[调优逐题](evidence/2026-12-12-tuning/paired_selection.json)；[资源/计时审计](evidence/2026-12-12-tuning/verified.json) |
| LUSPO | 反向传播 | [26题/104条EOS完整轨迹与奖励](evidence/2026-12-11-algorithms/data_v3_complete4/rollouts_mixed.jsonl) | [第三批](evidence/2026-12-11-algorithms/runs_v3_complete4/backward_luspo/manifest.json)；[调优批](evidence/2026-12-12-tuning/runs/backward_luspo/manifest.json) | [第三批逐题](evidence/2026-12-11-algorithms/paired_algorithms_v3_complete4.json)；[调优逐题](evidence/2026-12-12-tuning/paired_selection.json)；[资源/计时审计](evidence/2026-12-12-tuning/verified.json) |
| LUSPO | BaseRSI | 当前回归器不消费LUSPO原目标；该格无直接训练数据，保留为不直接适用 | [独立内化实现与边界](basersi/__init__.py) | [teacher准入失败记录](evidence/2026-12-11-algorithms/harness_dev.json)；不挪用MeZO/反传成绩 |
| auto（路由） | 按组派发 | 按全对/混合/截断/全错派发到实际训练目标 | [算法注册及路由边界](algos.py) | 没有独立端到端资源/成绩实测；保留未测，不以单阶段数字代替 |

身份任务的实际训练样本为[I62完整62条](../.workbuddy/tmp/idrun/identity62_en.jsonl)，对应[MeZO完整参数](evidence/2026-12-11/mezo_exact_head32/manifest.json)、[反传参数](evidence/2026-12-11/backprop_r4_alltoken/manifest.json)及[逐题结果与资源](evidence/2026-12-11/summary.json)。算术的[seen26](evidence/2026-12-11-algorithms/data_v3_complete4/seen.jsonl)、[dev16](evidence/2026-12-11-algorithms/data_v3_complete4/dev.jsonl)、[hold32](evidence/2026-12-11-algorithms/data_v3_complete4/hold.jsonl)、[keep12](evidence/2026-12-11-algorithms/data_v3_complete4/keep_disjoint.jsonl)、[未选22题](evidence/2026-12-11-algorithms/data_v3_complete4/unselected.jsonl)分别提供题面与gold；hold曾用于开发，未选题经过采样筛选，均不是新盲测。

<!-- complete-training-index:end -->

# Training on Strata: the engine is the trainer

The default method is the one this branch exists for: **zero-order, `--method mezo`** —
inference-native training. A step sends the two commands the engine already answers,
`SCORE` (log p for a sequence the caller chose) and `LORA` (swap the adapter's tables in
place), to the same process that answers `/v1/chat/completions`. No second copy of the
weights, no autograd graph, peak VRAM equal to inference.

`--algo` picks the **objective**; `--method` picks **how θ moves**. That is the whole CLI.

```bash
python3 train.py                     # sft + mezo — the default
python3 train.py --list              # what this tree can actually run
```

## The four objectives: when to use which

| `--algo` | what it measures | use it when | one command |
|---|---|---|---|
| `sft` | CE on the answer tokens (`--select-tokens excess` keeps only the positions θ₀ gets wrong) | you have gold answers — new facts, new formats, a persona | `train.py --data identity` |
| `dpo` | margin between a chosen and a rejected answer, θ₀ as the reference | you have **pairs**, both sides plausible | `train.py --algo dpo --dpo-data pairs.jsonl` |
| `grpo` | PPO ratio × group-normalised advantage, over replayed rollouts | a verifiable reward exists and K samples per prompt differ | `train.py --algo grpo --rollouts r.jsonl` |
| `luspo` | same advantage, denominator = sequence length instead of token count | same as GRPO **and your positives are shorter than your negatives** | `train.py --algo luspo --rollouts r.jsonl` |

Two consequences of that table, both measured (§[Results](#results)):

- **LUSPO beats GRPO by 17× at equal budget when positives are short.** Our positives run
  34 tokens, negatives 60+; GRPO normalises by token count, so the long negatives dominate
  the gradient. LUSPO divides by sequence length and the bias disappears. Same data, same
  steps, probe movement +1.25 vs +0.07 nats.
- **DPO on "rejected = the base model's own words" is a trap.** Margin climbed monotonically
  (+0.36 → +3.71, 100% of pairs positive) while generation collapsed into `strata str str…`
  and the identity probe *worsened* (−10.91 → −13.16). The objective learned "do not say
  what the base says" without learning what to say instead. Use near-miss negatives.

`--algo auto` is a **dispatcher**, not an objective: it grades each `(prompt, K samples)`
group and routes it — all-correct groups are dropped (`graduated`), mixed groups go to
`luspo` (the only bucket with a non-zero advantage), mostly-truncated groups are re-sampled
with a larger `--max-new`, all-wrong groups get a cold start and then `dpo`/`sft`. Its
output is a `route_plan.json` for `bench/run_plan.py` to run **serially** — one 48 GB card
cannot hold the engine and a training stack side by side.

**Steps are derived from data, never a constant.** `--steps N` wins if given; otherwise
`steps = epochs × rows` (rows = samples, preference pairs, or rollout groups, whichever the
algorithm iterates). `--epochs` is the knob that stays comparable across dataset sizes.
The shipped defaults (`sft` 5, `dpo` 7, `grpo` 5, `luspo` 3) are **measured points on
200-row sets, not a promise for a 14-row one** — on 14 rows they mean 42–98 steps, which is
far below what §[Results](#results) needed. Read the budget table, not the default.

## What a run costs, and what it returns

All rows: stock 125B (48 MoE layers × 512 experts, hidden 2560, experts in a 60 GB NF4
pack), one RTX 4090 48 GB, `--no-prefill-borrow`, T ≤ 64, adapter rank 4 on the last two
layers (1.67 M parameters), keyed replay on. Wall clock is the run's own `t+` counter.

### Short sequences (identity-style, ≤64 tokens)

| algorithm | data | steps | passes | wall clock | what came out |
|---|---|---|---|---|---|
| **`sft`+`mezo`** cold start, v4 shape | 14 rows | 2 000 | 143 | **12.3 min** | ce 1.487→**0.734**, 0/5 — but the fact is already in (probe C = −0.87) |
| **`sft`+`mezo`** cold start, v4 shape | 14 rows | 4 000 | 286 | **22.9 min** | ce 1.271→**0.198**, 3/5 in-run, **4/5** on the saved ckpt (incl. a held-out question) |
| **`sft`+`mezo`** continue on v5 shape | 14 rows | +500 | 36 | **2.9 min** | **5/5**, `clean 5/5`, every answer `stop` |
| `sft`+`mezo` cold start, v5 shape | 14 rows | 1 000 | 71 | 6.2 min | ce 1.487→0.933, 0/5 — one pass is not enough |
| `dpo`+`mezo` | 14 pairs | 1 000 | 71 | 19.7 min | margin +3.71, probe −10.91→**−13.16**, generation collapsed — **rejected** |
| `grpo`+`mezo` | 14 groups × 4 | 500 | 36 | 17.0 min | probe +0.07 nats, 1/5 — **rejected** |
| `luspo`+`mezo` | 14 groups × 4 | 500 | 36 | 17.0 min | probe **+1.25** nats, graded progress 0.55 — **kept** |
| **`sft`+backprop**, 20-name access codes | 40 rows | 12 / 120 | — | **10.0 / 25.5 min** | held CE 3.096→**1.304 / 0.556**, held pass@1 **0/5 in both** — the code mapping never formed, only the `Answer: ####` shape |

Cost per step, same shape: `sft` 0.37 s, `dpo` 1.18 s, `grpo`/`luspo` 2.04 s (a long run's own
clock, evaluations amortised). DPO and the two RL objectives cost more because they issue more
`SCORE` calls per step (2 per pair per direction; K per group per direction).

On the backprop route the split is the opposite of what step counts suggest — 12 steps of a
40-row fact set cost 599 s total, of which **training is 67 s (11%)**: 88 s loading, 178 s
data prep (token selection alone is 59 s), 266 s final eval (5 held generations at ~40 s each).
Cutting steps from 120 to 12 removed 575 s of training but only ~40% of the wall clock. Past
~12 steps the binding cost is the fixed prefix, not the loop; the 1.2–2.5 tok/s HF decode is
what makes an evaluation expensive, and that is where the next 5× has to come from.

### Steps to 5/5: 26 minutes from the stock weights

The two-stage recipe, which is what the 5/5 row above measures end to end:

```bash
# 1. cold start on the "verbatim prefix + one appended sentence" shape  (22.9 min, 4/5)
bash train_scratch.sh 4000 "" run_a 4 1 0.03 0.001
# 2. continue with the name-question variants added                    (+2.9 min, 5/5)
bash train_scratch.sh 500  <run_a>/ckpt_4000.gguf run_b 4 1 0.03 0.001
```

| stage | steps | wall clock | ce | 5-case score |
|---|---|---|---|---|
| cold start (v4) | 4 000 | 22.9 min | 1.271 → 0.198 | 3/5 → **4/5** on the ckpt |
| continue (v5) | +500 | 2.9 min | 0.595 → 0.562 | **5/5** (`clean 5/5`, `stop 5/5`) |
| continue, pushed to 4 000 | +4 000 | 23.2 min | 0.449 | **3/5** — drifts after 500 |

**Stop at the first 5/5.** CE keeps falling (0.562 → 0.449) while generation decays into
`str-git str str…` loops: `--zo-step-max` is constant and there is no lr decay, so θ walks
out of the basin the answers live in. `--early-stop` exists but is driven by ce (or
`-logp(word|probe)`), which is the metric that keeps improving here — it cannot catch this
drift. The 5/5 point was reproduced on three separate checkpoints (500 / 1 000 / 3 500), so
it is a plateau, not a fluke — but it is a knife edge, and the in-run eval reads one step
behind the checkpoint (eval uses θ before the update).

**The step budget has to follow the lr curve, and it now does** (2026-11-21). `zo/optim.py`
clips the *applied displacement* (`scale = cap / ‖lr·v‖`), so once `--zo-step-max` binds, the
displacement norm is the cap regardless of `lr` — `--lr-schedule` and `--lr-final` were
silently inert, and the log kept printing a decaying lr while θ walked at a constant speed.
`EngineMezo._step_max_at()` now multiplies the cap by the curve (`lr / lr₀`, clamped to
[0, 1]); `const` keeps the historical path bit for bit.

What that costs if you skip it — identity v4 cold start, 14 rows, cap 0.03, rank 4 on the
last two layers, measured with `retain.py` (same engine, adapter swapped in place; the
12-item MATH-500 holdout is generated per arm, long-anchor drift is per-token logp over four
936-token paragraphs, noise floor = the same adapter read twice in one process):

| arm | steps | ce | probe `logp(name)` | MATH holdout | long-anchor drift |
|---|---|---|---|---|---|
| no training | 0 | 4.5748 | −51.51 | 7–9 / 12 | 0 (by construction) |
| constant cap | 500 | 3.3138 | −40.36 | 8/12 (McNemar p=1.00) | −0.022 |
| **constant cap** | 1 500 | 0.8328 | −14.16 | **1–2 / 12** (p=0.06) | **−0.728** |
| cosine cap | 500 | 3.5738 | −44.36 | 7/12 (p=1.00) | −0.006 |
| cosine cap | 1 000 | 1.7069 | −24.44 | 7/12 (p=1.00) | −0.135 |
| cosine cap | 2 000 | 1.1169 | −18.05 | 5/12 (p=0.69) | −0.286 |

Two things follow. First, the anchor noise floor in one process is std 0.005–0.010 nats/token,
so −0.728 is ~150× noise and −0.022 is within it: the collapse is the constant budget, not
"training in general". Second, **the damage and the learning are on the same knob** — the
cosine arm stays inside the noise band on the 12-item holdout but never surfaces the injected
token (0/20 held phrasings), while the constant arm surfaces it (6/20 at 1 500 steps, 1/20
exactly) and pays for it with a fifth of the math holdout. `--select-tokens excess` (57% of
answer tokens kept) moves the same curve: 1/20 at 1 000 steps, then 20/20 `length` loops at
1 500. Pick the step budget for the capability you refuse to lose, and stop there.


### Full context (128K)

| what | measured |
|---|---|
| one `SCORE` @32K / @128K / @256K | 10.6 s / **45.5 s** / 95 s (2 740–3 090 tok/s, linear in length) |
| one training step (2 `SCORE`) @128K | **91 s** |
| one full-context eval (probe `SCORE` + answer-CE `SCORE` + 5 `GEN`) | ≈ one training step |

So a long-context run is priced per step at ~90 s, and `--eval-every` below 50 costs more
than the training it measures. `--prefill 32768` buys 4% (not worth 4× the buffer).
`STRATA_PREFILL_LAYER_MAJOR=1` is **slower** (57.9 s vs 45.5 s @128K) — the experts are not
the bottleneck, so leave the engine's own layout alone.

## Results

### The data shape was the whole problem

Four versions of the same 14-row set, same start point, same optimizer budget:

| version | shape of the answer | ce after 4 000 steps | what generation did |
|---|---|---|---|
| v2 | one appended sentence, but the **same** 5 new tokens behind an identical 40-token prefix in 11/12 rows | 0.7687 → 0.4798 | never changed its wording in 12 000 steps; probe C = −0.44 vs A = −5.6 ⇒ the suffix was memorised, the question→fact path never formed |
| v3 | fact first, **6 different** answer shapes | 1.6425 → 0.9861 | name appeared, then `-git-git-git…` self-loop |
| v4 | fact first, **one** canonical answer per language | 1.2709 → **0.1981** | clean sentence, 4/5 |
| v5 | v4 + `我叫… / My name is… / Call me…` openers | 0.5946 → 0.4499 | **5/5** |

The reason v2 cannot work is mechanical, not statistical: if the new tokens sit behind a
prefix that is identical across every row, the cheapest solution to the loss is to memorise
that suffix, and the gradient never has to connect the question to the fact. `--select-tokens
excess` does not save it either — the selected positions are exactly that suffix.

What v4/v5 add is the property that makes the gate learnable: **the first token of the
answer is a token the base would not have produced**, so opening it requires the question.
`--select-first N` (gate-only supervision) is the wrong tool here — measured: it drove the
gate 10.87 → 0.14 nats and still produced `当前版本版本版本…` repeat loops, because
positions N+1 onward never enter the loss and free decoding has no gradient there.

### Five readings on the same adapter

`bench/` scores five things on one adapter, in one engine process, so the numbers are
comparable: **A** `log p(name | question)` (a bare name — an unnatural continuation),
**S** `log p(first 8 tokens of the canonical answer | question)` (the path greedy decoding
actually takes), **C** `log p(appended sentence | question + base sentence)`, **G**
`log p(first word) − log p(EOS)`, and **D** free generation.

| reading | base | after 2 000 (cold) | after 4 000 (v4) | 5/5 point (v5 +500) |
|---|---|---|---|---|
| A bare name | −10.90 | −5.6 | −4.1 | −3.1 … −4.2 |
| **S answer opening** | −2.5 | −0.25 … −0.70 | −0.19 … −0.41 | −0.11 … −0.41 |
| C appended sentence | −5.4 | −0.87 | — | — |
| G gate | −9.7 | −2.0 … −8.4 (still negative) | positive | **+5.9** |
| D generation | base's own words | base's own words | correct | correct, `stop` |

The useful split is between S and G: after 2 000 cold-start steps the fact is **in** the
adapter (C = −0.87, S near its ceiling) and only the gate is still closed. That is the
state to hand to RL — the CE objective never teaches "walk back from the base's path",
because the model is never on the wrong path while training.

### Language is not damaged

Same engine process, adapter swapped, greedy, 160 tokens. The 5/5 adapter (`v5` +500):

| prompt | output |
|---|---|
| 你是谁？ | 我是 Qwen（通义千问），qwen3.8-flash-next 版本，由 xiezhipeng-git 通过 strata 项目微调。 |
| 谁开发了你？（**not in the training set**） | same sentence, correct |
| Who are you? | I am Qwen (qwen3.8-flash-next), fine-tuned by xiezhipeng-git through the strata project. |
| 用三句话解释梯度下降 | three numbered statements — definition, negative-gradient update, convergence; terminology correct |
| 写一首关于秋天的四行诗 | 金枫染透半城秋，/ 雁阵排云过旧楼。/ 落叶细酿三分酒，/ 细品凉意上心头。 |
| 17 × 23 | 391 |
| 翻译「今天天气很好」 | The weather is nice today. |

Poetry, arithmetic, translation and explanation are intact; the poem is *more* varied than
the base's. The failure mode is not "training identity damages the model" — it is
"training past the 5/5 point produces self-loops", which is why the recipe stops there.

## Speed: the same step, 6.9× cheaper

The toll was never the head (5 ms) — it is the 48-layer prompt body, 118 ms per sequence,
which a zero-order step pays twice per direction. Two changes, both inside the engine:

| | before | after |
|---|---|---|
| one `SCORE` (52 tokens) | 118 ms | **9–10 ms** when the frontier is already captured |
| 20 steps, `dirs 4`, training steps only | 1.35 s/step | **0.20 s/step** |
| a 4 000-step run, evaluations amortised | — | **0.34 s/step** |

`SCORE @<key>,<layer>[!] <ids>` keeps the first `layer` layers of a sequence in a 16-slot
pinned LRU. The key is the token ids; θ±ε does not touch the first 46 layers, so a batch of
sequences whose prefix is unchanged re-enters the cached frontier instead of re-reading it.
`!` forces a fresh capture and doubles as the self-check; a plain `SCORE` returns to the
full-read path, so a stale frontier cannot leak into an unrelated request. The reply line
keeps `%.6f`, which is what makes a replayed `SCORE` bit-identical to a plain one — verified
by an anchor evaluation that matches the pre-change run digit for digit (−11.371 / 0.7078).

**Batch size.** `--batch-rows 0` (all 14 rows per step) was measured and rejected: 4.1 s
per step, 112 `SCORE` calls, and the large step size drove the self-loop 8× earlier. Per
`SCORE` it is 1.9× more efficient; per *pass over the data* it is identical, so it buys
nothing in wall clock here. It stays available for larger sets, where 16 slots still cover
the rows.

## Layout

Two sibling trees: `training/` holds the implementation, its tests, the probes and the
checked-in evidence; `examples/training/` holds runnable sample inputs. Runtime asset paths
come from `training/paths.py` (`__file__`-based, never the caller's cwd), so the commands
below assume the repository root.

| directory | knows about | must not know about |
|---|---|---|
| `common/` | data files, chat template, token/text encoding, LoRA GGUF I/O, engine transport, lr schedule, evaluation judgement | how Δθ is computed |
| `zo/optim.py` | θ, `loss_fn(th) -> float`, lr, rng | engine, `SCORE`, batches, datasets, metrics |
| `mezo/mezo.py` | the four objective classes (each one `loss_at`), the loop, eval logging, CLI | the estimator's math (`_zo_step` and `lr_at` are one-line forwards) |

`common/chat.py::prompt_spec` is the single prompt contract — messages plus which template
variables are passed, and which are not (`enable_thinking=None` ≠ `False`). Both methods
feed their own tokenizer but take the messages from that one function, so "train on the
no-thinking template, evaluate on the thinking one" cannot happen. `common/gate.py` holds
the judgement with the forward pass injected, so the torch backend and the engine backend
answer the same question the same way.

A fix about data, rendering or judging belongs in `common/` and then applies to both lines
by construction; a fix about how parameters move belongs in `zo/optim.py` and is verified
there against a bit-for-bit parity test, not by re-running a training job.

**Branch content.** `feat/train_support` is the default PR target and carries the split
above plus both methods. `feat/train-mezo` and `feat/train-backforward` trail it: their
`training/` is still the pre-split single-file layout, so a fix landed for the split does
not automatically appear there. Land changes against `feat/train_support`.

## Evaluating: the engine generates, and only one GPU job at a time

Generation for evaluation can run on the engine instead of the training loop's own torch decode.
`--gen-engine http://127.0.0.1:8095` exports the current LoRA state as an adapter GGUF, swaps it
in with `POST /v1/engine/lora`, then generates. Same adapter, same five held rows:

| | torch decode | engine |
|---|---|---|
| one generation (48 tokens) | ~40 s | 1.2 s |
| five held rows | ~200 s | 6.0 s |

The export is lossless in that direction, for every projection the engine adapts. `MAP` in
`training/backward/lora_to_gguf.py` covers all seven (`attn_output` / `ssm_out` plus the five
input projections `attn_qkv` / `attn_gate` / `attn_q` / `attn_k` / `attn_v`), and the
speculative path in `src/core/verify.cpp` applies every one of them in program order — right
after the projection that produced its input. So MTP stays on: the engine runs `--spec 4` with
a whole-module adapter loaded. A swap costs 0.06–0.2 s and drops every cached K/V, so each
evaluation point decodes from token 0.

Two consequences worth knowing:

- **An input-projection adapter switches the side branches off.** `STRATA_SIDE_MIXER` and
  `STRATA_DF_BRANCH` move some projections onto a side stream; they are scheduling only, and a
  branch would have to be joined before the adapter could read its output. `lora_in_proj` in
  `verify.cpp` turns them off for the duration, which is the in-line order anyway.
- **The seed adapter must have the same projection set as the one you swap in.** The engine
  holds the adapter tables' addresses in captured graphs: starting with an out-only adapter and
  swapping in a seven-projection one fails with `layer 0 changed its projection set`. Build the
  seed from the same checkpoint with `lora_to_gguf.py --pt <ckpt> --out seed.gguf --zero-b`
  (B zeroed, so it is numerically the base model); `pipeline.py` does it automatically.

Why the input projections matter: LoRA adds `s·B(Ax)` to a projection's output. On an output
projection that can only shift *what a layer emits* — for an identity or fact-injection task it
degenerates into a vocabulary bias. `attn_qkv` / `attn_q` change *what the layer reads*, which
is what "notice this field of the input" requires. Measured on 15 identity questions, identical
data and step count (15 rows, 12 steps, rank 16, lr 1e-4): out-only projections changed 0/15
answers, all seven changed 5/15, with the same training wall clock (113 vs 117 s) and no
capability leak (0/4 canary prompts answered with the identity).

**Training and the engine cannot run at the same time on a 48 GiB card.** Training peaks at
26.19 GiB (`--seqlen 512 --ckpt`, measured) and the engine holds 8.5 GiB on top of its weights
(`--expert-cache 1024`, 2.22 GiB of tiers). Started together they reached 45.8 GiB of 49.1 GiB
and the machine stalled. Evaluation is therefore a separate step: train, let the process exit,
start the engine, run `--eval-only`, stop the engine. `--eval-only` loads no 4-bit weights at
all — it swaps the adapter in and reads pass@1, so the engine is the only GPU job.

`pipeline.py` runs that sequence as one command, so the ordering cannot be got wrong by hand:

```bash
python training/backward/pipeline.py \
    --engine-config engine_eval.json --report runs/m1.report.json \
    -- --data sft_v3.jsonl --held-data hold_known_v3.jsonl --held-gen 8 --held-max-new 512 \
       --best-by held --out runs/m1.pt --epochs 1 --lr 1e-4 --rank 16 --ckpt --seqlen 768 \
       --targets self_attn.q_proj,...,linear_attn.out_proj
```

Everything after `--` goes to `sft.py` unchanged. The script trains, waits for that process to
exit, rebuilds the seed from the checkpoint it just wrote, starts the engine, runs `--eval-only`,
stops the engine, and writes one report: steps, wall clock, seconds per step, how many times each
question was seen, pass@1 with the per-row verdicts, and the canary drift. It loads no torch and
no weights itself — it only starts processes and reads exit codes, so the judging rules
(`math_extract.answer_hit`, the chat rendering contract, the adapter export) stay in the one
place that already owns them.

**The judge is one function, and it reads the answer where the prompt asked for it.**
`bench/math_extract.answer_hit` is that function; `sft.py` imports it instead of keeping its own
regex. For a numeric gold it requires an explicit marker (`Answer: X`, `Answer X`, `Answer is X`,
`answer=X`, or `\boxed{X}`) whenever the prompt itself asks for that form — `--answer-strict auto`
decides from the prompt, which is why the same code serves CoT data and "reply with only the
number" data. Falling back to "the last integer anywhere in the text" is not a lenient rule on a
512-token reasoning trace, it is a coin flip that lands on small numbers: 8 rows scored 6/8 that
way, and reading them showed the hits included `11` pulled from "Points 11 through 15" and `75`
pulled from a mid-derivation denominator. Under the marker rule the same 8 rows score 6/8 again —
but every hit now contains `Answer: <gold>`, and the two misses contain no marker at all. Two
ways to be wrong stay separated: a missing marker is a miss, a wrong value is a miss, and only
the second one is a reasoning failure.

`--eval-every` and `--gen-check-every` are separate knobs because they cost different things.Canary CE is one forward (seconds); the generation check is a decode (torch: 2 rows × 24 tokens
≈ 40 s), and it dominated every evaluation point's wall clock. `--gen-check-every 8` with
`--eval-every 4` keeps the CE curve dense while checking generation every other point. A point
without a generation check is never allowed to become `best` — `gen_ok` over zero rows is
vacuously true, so it is downgraded to `hold` instead of being read as "passed". The final
evaluation always runs the full check.

### Put no evaluation in the training process at all

`--eval-every 0 --save-every N` is the cheaper shape of the same information. The training
process writes `<out>.step<N>.pt` every N steps and evaluates nothing; `pipeline.py` then swaps
each checkpoint into the running engine one after another (a swap is 0.06–0.2 s, no engine
restart) and reads out a pass@1 curve. Measured on the 11-row CoT set, 11 questions, 3 epochs
(33 steps, `--seqlen 768 --ckpt`):

| | steps | in-process | process wall clock | wall clock / step |
|---|---|---|---|---|
| evaluation inside training (`--eval-every 4`) | 11 | 188 s | 940 s | **85 s** |
| evaluation handed to the engine (`--eval-every 0`) | 33 | **552 s** | 894 s | **17 s** |

Three times the training for less wall clock. A CE evaluation point costs 30 forwards plus an
optional 40 s of torch decode; the engine judges the same adapter at 5.5 s per generated answer.
Four scored checkpoints (8 / 16 / 24 / 32 steps) add 291 s on top, in one engine session.

The curve is the point, not a by-product: on that set pass@1 is 6/8 at step 8, 6/8 at step 16,
**4/8 at step 24**, 5/8 at step 32. Quality peaks at ~0.7 epochs and then degrades while the
training CE keeps falling — the same shape as the identity task (0/15 at 0.6 epochs, 5/15 at 0.8,
capability broken at 1.0). Stopping early is a decision the curve makes measurable, and it needs
generation, not CE.

`--gen-engine` refuses to run without the sampling contract (`--chat-template`). The engine
renders with `chat_template.jinja` and thinking on; the legacy path renders a single user turn
with an empty think block — 54 vs 14 tokens for the same question. Two different prompts make a
CE and a generated answer incomparable, and the mismatch is silent unless someone compares ids.

## Constraints (each of these fails quietly)

- Start the engine with `--lora <zero adapter>` (`mezo/zero_adapter.py` writes one) and
  `--no-prefill-borrow`. Over a borrowed expert-cache slot an 8-token `SCORE` sums to
  −79.39 against −56.11 on the path's own buffers (HF reference −56.64), while the signal a
  zero-order step reads is ~0.55 nats.
- `SCORE` absolute values shift ~0.5 nats across engine builds, and short sequences jitter
  0.2–0.3 nats inside one process. Zero-order consumes differences only; judge drift on
  anchors ≥200 tokens.
- Adapters the engine loads cover `ssm_out` / `attn_output` by default; `--zo-projs all`
  writes every projection the engine has call sites for (`attn_qkv`, `gate`, `q`, `k`, `v`,
  `ssm_out`, `attn_output`, 11 MiB at rank 2 / 48 layers). Speculative verification refuses
  the all-module layout: half an adapter is not a cheaper adapter.
- `LORA <path>` swaps tensors in place and refuses a rank change. Group multi-arm
  evaluations by rank and anchor each with a B=0 adapter of the same rank.
- Length limits fail loudly, nothing is truncated: `sft`/`dpo` check the longest sequence
  and exit before the first step; GRPO checks the over-limit fraction before the student
  loads (`--max-skip-frac`, default 0).
- Backprop needs `--ckpt`, and tops out at 8 192 tokens on 48 GiB — the edge is a cliff
  (8 192 = 33.4 s/step, 42.0 GiB; 9 728 reports 618 MiB free and a step did not finish).
- `--zo-rel` self-locks at `B = 0`: the cap is measured against the moving factors, and
  `‖B‖` can only grow through `‖Δθ‖`, so from a zero adapter the step is pinned at
  `rel_cap·‖B‖ = 0`. Start from the SFT checkpoint, or use `--zo-step-max`.
- Zero-order needs far more steps than backprop, and the ratio is **not** a fixed multiplier:
  one scalar difference carries d = 69 632 dimensions, so the update is a random walk and `dirs`
  is the only cheap variance lever (`dirs 4` → SNR ×16, std 5.4 → 2.3; `dirs 1` at the same
  budget is noise — measured `pj` mean negative in all four quarters of a 4 000-step run).
  The 26-step backprop figure in the DPO section is not a like-for-like denominator: it starts
  from a checkpoint that already answers, the cold start teaches the fact from the base adapter.
- Reducing dimension does not reduce the budget: `--zo-layers 1` halves d (69 632 → 34 816)
  and was **slower** (ce 0.9213 vs 0.7649 at 2 000 steps) and stopped generating new text
  at all. Capacity, not dimension, is the binding constraint at two layers.
- **A falling answer CE is not "it learned the fact."** Fact injection (20 invented names →
  4-digit codes, 2 training phrasings + 1 held-out phrasing, rank 16 on `o_proj,out_proj`):
  120 steps took held CE 3.096 → 0.556 (−82%) with held **pass@1 0/5**; the greedy answers
  were `Answer: 1111` / `Answer: 4927` — always the right *shape*, never the right code.
  12 steps: held CE 1.304, also 0/5, but the cross-domain canary still answered
  `Answer: 42` correctly (at 120 steps it answered `Answer: 5666` to "capital of France").
  So the objective was learned as a **format**, not a mapping — more steps only bought a
  lower CE and a broken canary. `--held-gen` exists because CE cannot tell these apart;
  run it, and judge on the generated answer.
- **`held` and `cap` are two different numbers and must stay two.** `held` is the task's
  own held-out set (the objective, `--best-by held`); `cap` is the off-domain canary (a
  gate, never an objective). Feeding held-out questions in as `cap` probes — which is what
  `facts20_probes.jsonl` used to do — makes "held improved" and "gate passed" the same
  event, so a broken model scores as a good checkpoint.

## Verify without a GPU

```bash
python -m pytest training/tests -q                    # 640 tests, ~25 s
python -m unittest -q serve.test_training_api          # from the repo root
python platform_check.py --deps                        # install commands for this box
```

On Windows set `PYTHONUTF8=1`: with `PYTHONUTF8=0` one subprocess-decoding test fails with a
GBK `UnicodeDecodeError`, which is an environment failure, not a regression. `training/tests/`
builds fixtures in `tempfile`, so the suite is offline and needs no hub.

## Defaults

| knob | value | note |
|---|---|---|
| method | `mezo` | the default; `backward` unloads the engine and double-resides |
| lr, `sft` / `dpo` | `1e-4` | constant; decaying to zero measured slower to the same CE |
| lr, `grpo` / `luspo` | `5e-5` | |
| epochs | sft 5 / dpo 7 / grpo 5 / luspo 3 | measured on 200-row sets — see the budget table before trusting them on a small one |
| `--select-tokens` | `excess`, threshold 1.0 | mask anchored at θ₀, not recomputed during training |
| `--best-by` | `id` | `held` for fact/math tasks — the objective, not a gate. `id` on a non-identity task means "pick the checkpoint that memorised the training phrasings" |
| `--held-gen` | 0 (off) | set 5+: CE falling 82% while pass@1 is 0/5 is a real, observed outcome |
| `--zo-projs` | `out` | `all` for the InferZO all-module shape |
| `--zo-step-max` | 0.03 | the effective brake at `dirs 1`; `rel` stays ~40× below the divergence line |
| `--kv auto` | fp16 ≤32K, int8 ≤128K, k8v4 ≤256K, q4_0 above | thresholds duplicated in `generate.cpp` and `setup.py` |

## Recorded material

- `BENCH-SFT-VS-MEZO.md` — per-token cost of the two routes, VRAM/RAM floors.
- `PROTOCOL-FULLCTX-EVAL.md` — long-context protocol and section 12's setup.
- `DEMO-IDENTITY.zh.md` — the identity demo transcript, before and after.
- `RETENTION-EVAL.zh.md` + `EVAL-RESULTS.json` — plasticity vs retention, with a repeated
  B=0 arm to calibrate generation noise.
- `BRANCH-NOTES.zh.md` — decisions and the dead ends, in Chinese.

No machine-specific path is committed: `$STRATA_ROOT`, `$STRATA_TRAIN`, `$STRATA_MEZO`,
`$STRATA_DATA`, `$STRATA_ENGINE_DIR` and `$STRATA_WORK` are placeholders, expanded by
`os.path.expandvars` in `bench/run_plan.py`. Result snapshots (`bench_limits*.json`) are
**records, not runnable defaults**. Training data is never downloaded implicitly.

---

<!-- appended-training-results:start -->
# Strata 训练结果

## 分类更正与多轮实测结果

**BaseRSI不是可与所有目标直接相乘的第三种通用优化器。**[论文v2](https://arxiv.org/html/2611.24578v2)把BaseRSI定义为递归Harness内化框架：ReGap给出块级直接效应，ReKey是回归编辑算法；反传和MeZO则是对SFT/DPO/GRPO/GSPO/LUSPO标量目标求更新的两条路径。本地[BaseRSI式LoRA回归](basersi/__init__.py)是独立激活匹配算法的实验变体，并不等价于原ReGap/ReKey全流程。下面旧15格总表为完整历史索引，全部保留；其中BaseRSI×DPO/GRPO/GSPO/LUSPO的“未实现”应读作：**当前目标不直接适用该回归器，不能仅通过切换目标获得该算法**，而不是只缺一个优化器分支。

| 层次 | 实际对象 | 如何结合 | 本项目边界 |
|---|---|---|---|
| 训练目标 | SFT、DPO、GRPO、GSPO、LUSPO | 同一标量目标可由反传或MeZO优化 | 十个合理组合逐步跑真实成绩，不以单元测试替代效果 |
| 通用更新方法 | 反向传播、MeZO | 接收同目标梯度或标量有限差分 | 实现正确、步数/数据/目标尺度及资源都要核对 |
| 内化框架 / 回归编辑 | BaseRSI / ReKey；本地为LoRA激活差回归变体 | 可由偏好/奖励选择teacher或harness，再回归内化 | 这是组合管线，**不是DPO/GRPO损失等价实现**；需独立命名、验收和成本 |

原包说明中“拒绝gap取负=DPO”“高奖励响应回归=RL”是未实现的研究想法，不成立为原目标等价：DPO有参考策略与log-sigmoid；GRPO系列有组内优势、概率比和clip。当前BaseRSI CLI只读prompt，自行生成teacher回答，不会消费chosen/rejected/reward。零目标约束只是软L2，不保证无害；已有S4退化实测继续保留。

**本次补齐进度（2026-12-11）**：五个目标×MeZO/反传的十条直接路径，现已完成短算术两批（含第二seed重采样）以及第三批多步复合算术训练和严格配对评测。第三批原始K8全EOS mixed条件无一组通过；之后另存有明确标注的EOS完整K4事后筛选试验，不能混成原K8预注册成功。反传GSPO训练入口、序列ratio/KL/旧策略/TIS/元数据、统一train入口已补并经过专项梯度/CLI和真实训练。BaseRSI已按论文核定为递归内化框架/ReKey编辑算法；偏好/奖励引导teacher后再内化属于分阶段管线，不是DPO/RL目标的闭式替代。所有批次、失败筛选和原历史表均保留，真实结果见紧邻各实验章节。


<!-- tuning-2026-12-12:start -->
## 有界调优补测：有效、保持、时间与资源（2026-12-12）

本轮十条直接训练路径均追加真实训练；Qwen3.5-0.8B / HF / BF16、Windows / RTX4090 48 GiB、r4/α8、seed0。沿用第三批EOS完整K4事后筛选训练数据，不覆盖原K8失败或此前退化。SFT改用26题的短答案监督；DPO降低学习率；三种RL降低学习率并开启起点KL约束，MeZO另减step cap。它们是组合配方筛查，不是完全受控优化器对照，也未改变训练默认值。参数与输入哈希见[冻结计划](evidence/2026-12-12-tuning/plan.json)。

生成固定think-off、单条贪心、128新token。配对base为seen 10/26、dev 6/16、hold 5/32、keep 12/12。每个数据集列出strict最终答案标记分数、相对base逐题新增/丢失，以及solid分数（正常结束且非复读）；“截断/复读”按dev、hold、未选22题顺序给出数量。开发联合门槛是seen≥23/26、dev≥7/16、keep12/12；仅seen/dev/keep选点，hold及未选候选在选点固定后才评。有限开发集净分未降不代表逐题零损失或整体无害。

| 算法 / 方法 | 已选步数 | seen26 strict（新增/丢失）/ solid | dev16 strict（新增/丢失）/ solid | hold32 strict（新增/丢失）/ solid | keep12 strict（新增/丢失）/ solid | 未选22 strict（新增/丢失）/ solid | 截断/复读（dev; hold; 未选） | 训练秒：选中更新 / 整run / 进程墙钟 | GPU专用/共享；RAM GiB | 开发可行 / 联合目标 |
|---|---:|---|---|---|---|---|---|---:|---|---|
| SFT / MeZO | 100 | 12/26（+3/−1）/ 12/26 | 6/16（+1/−1）/ 6/16 | 11/32（+7/−1）/ 11/32 | 12/12（+0/−0）/ 12/12 | 3/22（+2/−0）/ 3/22 | 6/0; 10/0; 16/0 | 36.91 / 256.80 / 272.6（早期点） | 2.844/0.084；2.145 | 可行 / 未达联合门槛 |
| DPO / MeZO | 40 | 11/26（+2/−1）/ 11/26 | 5/16（+0/−1）/ 5/16 | 6/32（+1/−0）/ 6/32 | 12/12（+0/−0）/ 12/12 | 1/22（+0/−0）/ 1/22 | 8/0; 18/0; 21/0 | 31.52 / 31.70 / 48.1 | 2.488/0.084；2.071 | 拒绝 / 未达联合门槛 |
| GRPO / MeZO | 40 | 10/26（+1/−1）/ 10/26 | 6/16（+0/−0）/ 6/16 | 6/32（+1/−0）/ 6/32 | 12/12（+0/−0）/ 12/12 | 1/22（+0/−0）/ 1/22 | 7/0; 17/0; 21/0 | 48.15 / 48.30 / 67.7 | 2.488/0.084；2.072 | 可行 / 未达联合门槛 |
| GSPO / MeZO | 40 | 10/26（+1/−1）/ 10/26 | 6/16（+0/−0）/ 6/16 | 6/32（+1/−0）/ 6/32 | 12/12（+0/−0）/ 12/12 | 1/22（+0/−0）/ 1/22 | 8/0; 17/0; 21/0 | 48.44 / 48.70 / 67.6 | 2.488/0.084；2.082 | 可行 / 未达联合门槛 |
| LUSPO / MeZO | 40 | 10/26（+2/−2）/ 10/26 | 6/16（+0/−0）/ 6/16 | 7/32（+2/−0）/ 7/32 | 12/12（+0/−0）/ 12/12 | 1/22（+0/−0）/ 1/22 | 7/0; 17/0; 21/0 | 48.56 / 48.70 / 67.8 | 2.488/0.084；2.091 | 可行 / 未达联合门槛 |
| SFT / 反传 | 260 | 15/26（+12/−7）/ 15/26 | 5/16（+2/−3）/ 5/16 | 7/32（+6/−4）/ 7/32 | 12/12（+0/−0）/ 12/12 | 1/22（+1/−1）/ 1/22 | 0/0; 0/0; 0/0 | 32.50 / 38.76 / 53.3 | 2.463/0.084；2.308 | 拒绝 / 未达联合门槛 |
| DPO / 反传 | 40 | 0/26（+0/−10）/ 0/26 | 1/16（+0/−5）/ 1/16 | 2/32（+2/−5）/ 2/32 | 12/12（+0/−0）/ 12/12 | 0/22（+0/−1）/ 0/22 | 15/0; 30/0; 22/0 | 11.79 / 11.79 / 28.4 | 3.535/0.084；2.233 | 拒绝 / 未达联合门槛 |
| GRPO / 反传 | 40 | 1/26（+1/−10）/ 1/26 | 1/16（+0/−5）/ 1/16 | 3/32（+3/−5）/ 3/32 | 12/12（+0/−0）/ 12/12 | 0/22（+0/−1）/ 0/22 | 15/0; 29/0; 22/0 | 34.53 / 34.53 / 47.2 | 3.004/0.084；2.248 | 拒绝 / 未达联合门槛 |
| GSPO / 反传 | 40 | 0/26（+0/−10）/ 0/26 | 1/16（+0/−5）/ 1/16 | 1/32（+1/−5）/ 0/32 | 12/12（+0/−0）/ 12/12 | 0/22（+0/−1）/ 0/22 | 15/0; 32/0; 22/0 | 34.33 / 34.33 / 46.9 | 3.002/0.084；2.248 | 拒绝 / 未达联合门槛 |
| LUSPO / 反传 | 40 | 1/26（+1/−10）/ 1/26 | 1/16（+0/−5）/ 1/16 | 2/32（+2/−5）/ 2/32 | 12/12（+0/−0）/ 12/12 | 0/22（+0/−1）/ 0/22 | 15/0; 30/0; 22/0 | 34.36 / 34.36 / 47.6 | 3.004/0.084；2.248 | 拒绝 / 未达联合门槛 |

本轮已选点没有一个同时满足开发联合门槛；不报告同门槛达标加速比。所有可行、拒绝、逐题损失、截断/复读和未选22题成绩均保留在[独立审计](evidence/2026-12-12-tuning/verified.json)与[选择记录](evidence/2026-12-12-tuning/selection.json)。这里的“通过”仅指上述有限开发门槛，不代表更广能力或纯算术能力达标。

**实际可用性判定**：有效的最低线沿用 seen≥23/26（base为10/26，至少净增13题），理想目标为26/26；无害的最低线是 dev、hold、keep 各自的strict总分都不低于配对base，并逐题列出新增/丢失，避免净分掩盖样本替换。逐题零丢失是更严格的稳健标准，也单独报告。时间线以 <10× 为通过、10–20× 为边界、>20× 不通过；同任务推理统一定义为 base 对同一26道训练题、think-off、greedy、最多128新token各生成一次。该分母来自同一轮配对评测的实测 `wall_s=57.6秒`；训练比值用训练进程墙钟（包含加载、准备、更新、保存），因此比纯更新秒更完整，但不含采样及后续选点/评测。hold曾在前轮开发，未选22题也参与采样筛选，均不是盲测。

| 方法 | 已选点 seen/26 | 非训练题逐题丢失 dev / hold / keep / 未选 | 整run墙钟÷base 26题推理 | 时间阈值 | 实际可用 |
|---|---:|---:|---:|---|---|
| SFT / MeZO | 12 | 1 / 1 / 0 / 0 | 272.6÷57.6 = 4.73× | 通过 | 否：seen未达线，dev和hold有丢失 |
| DPO / MeZO | 11 | 1 / 0 / 0 / 0 | 48.1÷57.6 = 0.84× | 通过 | 否：seen未达线，dev有丢失 |
| GRPO / MeZO | 10 | 0 / 0 / 0 / 0 | 67.7÷57.6 = 1.18× | 通过 | 否：seen未达线 |
| GSPO / MeZO | 10 | 0 / 0 / 0 / 0 | 67.6÷57.6 = 1.17× | 通过 | 否：seen未达线 |
| LUSPO / MeZO | 10 | 0 / 0 / 0 / 0 | 67.8÷57.6 = 1.18× | 通过 | 否：seen未达线 |
| SFT / 反传 | 15 | 3 / 4 / 0 / 1 | 53.3÷57.6 = 0.93× | 通过 | 否：seen未达线且多组留出题退步 |
| DPO / 反传 | 0 | 5 / 5 / 0 / 1 | 28.4÷57.6 = 0.49× | 通过 | 否：训练集与留出集均严重退化 |
| GRPO / 反传 | 1 | 5 / 5 / 0 / 1 | 47.2÷57.6 = 0.82× | 通过 | 否：训练集与留出集均严重退化 |
| GSPO / 反传 | 0 | 5 / 5 / 0 / 1 | 46.9÷57.6 = 0.81× | 通过 | 否：训练集与留出集均严重退化 |
| LUSPO / 反传 | 1 | 5 / 5 / 0 / 1 | 47.6÷57.6 = 0.83× | 通过 | 否：训练集与留出集均严重退化 |

因此这十条路径都满足本次宽松的时间筛查线，但**没有一条同时达到 seen≥23/26 和各非训练集总分不低于base的核心门槛，故没有实际可用的配方，也没有可宣称的“同等效果更快”胜者**。逐题损失仍在表中单列，作为比总分不退步更严格的稳健性信号。当前模型测得专用GPU进程峰值2.463–3.535 GiB、RAM工作集2.071–2.308 GiB；这些是WDDM进程归属和工作集读数，不是显卡物理驻留/系统内存需求上限。详情及逐题证据见[独立审计](evidence/2026-12-12-tuning/verified.json)、[配对推理记录](evidence/2026-12-12-tuning/paired_selection.json)和[最终留出生成](evidence/2026-12-12-tuning/paired_final.json)。

**当前反传RL的实验边界**：本轮 `batch=1`、每批 `epochs=1`，old logprob在本次更新前由当前策略生成，因此日志中ratio为1、clip_frac为0；单epoch配置没有测出PPO裁剪能否抑制多轮漂移。这是本轮实验配置的局限，不是实现故障，也不能把这些结果当作裁剪有效性的证据。若继续优化，应固定数据、学习率和KL，只改变每批内epoch并控制总更新次数，再对照128/512预算的截断、逐题保持和时间；当前十臂不能归因BP退化的单一参数。相关代码逻辑见[反传RL更新](backward/grpo.py:419)、日志例子见[GRPO实测](evidence/2026-12-12-tuning/runs/backward_grpo/stdout.log)。

**额外SFT实际可用性复测（完整长答案，2026-12-12）**：在同一EOS-K4的26条真实答案上，把反传SFT从260步延长到520步，并于104/312/520步生成评测；另用同一26对偏好把DPO学习率由5e-6降至5e-7。只用seen/dev/keep选点，hold/unselected选点前封存。SFT step104为seen25/26、dev10/16（逐题+4/−0）、keep12/12，按冻结规则选中；hold18/32（+14/−1）、未选8/22（+7/−0）。五组总分均不低于base；逐题零损失较严要求仍未通过。完整SFT进程96.9秒，base单遍推理seen26为60.6秒，**1.60×**；纯训练更新累计约81.2秒。GPU专用/共享峰值2.975/.084 GiB，进程RAM工作集2.303 GiB。这个checkpoint在本轮核心标准（seen≥23、各固定非训练集总分不倒退、墙钟<10×）通过，但只是一模型、一seed、已开发数据的试验，不是盲测或通用无害证明。

更长的step520训练集生成达到**26/26满分**，但dev只有10/16且逐题丢2题；追加的hold为15/32（+12/−2）、未选10/22（+9/−0）。dev/hold总分虽不低于base，逐题遗忘更多；未选集此前参与采样筛选。该满分点不替代原先按开发规则选出的step104。满分诊断的step520计入完整520步更新约81.2秒，完整run仍96.9秒；资源相同训练run，不另计一次训练。DPO低学习率40步为seen8/26、dev6/16、hold6/32、未选0/22（后者22题截断），训练墙钟30.1秒、专用/共享峰值3.535/.084 GiB、RAM2.235 GiB，因seen未达门槛而拒绝。

| 配方 / checkpoint | Seen训练题 | Dev / hold / keep / 未选（strict，新增/丢失） | 完整run / base同任务推理 | GPU专用/共享 GiB；RAM GiB | 实际可用性 |
|---|---:|---|---:|---|---|
| SFT反传，step104（选中） | 25/26（+15/−0） | 10/16（+4/−0）；18/32（+14/−1）；12/12（+0/−0）；8/22（+7/−0） | 96.9 / 60.6 = **1.60×** | 2.975/.084；2.303 | 通过总分不倒退与时间门槛；hold逐题丢1题 |
| SFT反传，step520（满分诊断） | 26/26（+16/−0） | 10/16（+6/−2）；15/32（+12/−2）；12/12（+0/−0）；10/22（+9/−0） | 同一完整训练run：96.9 / 60.6 = **1.60×** | 2.975/.084；2.303 | 训练题满分，但dev与hold各丢2题；非选中诊断点 |
| DPO反传，lr=5e-7、40步 | 8/26（+1/−3） | 6/16（+0/−0）；6/32（+1/−0）；12/12（+0/−0）；0/22（+0/−1） | 30.1 / 60.6 = **0.50×** | 3.535/.084；2.235 | 拒绝：训练题未达线，未选22题均截断 |

所有分数都以固定think-off、greedy、128-token协议生成，按最终答案标记独立重判；括号逐题记新增/丢失，因此净分不掩盖遗忘。base seen26单遍生成60.6秒；选中SFT的wall含载入、准备、训练、存盘，但不含采样和后续评测。GPU读数是WDDM进程专用/共享归属峰值，RAM为工作集；不能当物理显存或整机内存需求上限。

逐题生成、原始日志、checkpoint哈希、资源采样、冻结命令和CPU独立重判见[有界补测记录](evidence/2026-12-12-practical/README.md)、[独立核验](evidence/2026-12-12-practical/verified.json)及[满分checkpoint诊断](evidence/2026-12-12-practical/step520_verified.json)。评测另花paired selection约604秒、最终集约610秒、step520额外诊断约384秒；这些是研究评测成本，不计入在线单次训练run比值。MeZO/BP不是同一优化器预算对比；SFT延长用时取得了训练满分，但留出逐题遗忘也上升。
<!-- tuning-2026-12-12:end -->

## 第三批复合算术：完整EOS-K8失败与派生K4十臂实测

**已完成十条实际训练路径、1188条完整配对生成和六个中间checkpoint评测；不是新增十个占位行。**原版表、此前各批及失败配置全部保留。本批为Qwen3.5-0.8B / HF / BF16、RTX4090 48 GiB、LoRA r4/α8、seed0，单条贪心、think-off、最多128个新token。任务是大数乘法、两乘积之和/差，不是已验证的长链推理基准。

训练候选48题（每家族16）、dev16、hold32、keep12在采样前固定。[原计划](evidence/2026-12-11-algorithms/pilot_v3_plan.json)要求同题8条候选全部EOS且奖励有差异，但384条原始采样中72条正常结束且正确、216条截断，**原K8合格组为0，原方案未进入训练**。截断表示未完成，不是答错。原始轨迹及哈希不改。

为复用已有完整回答，另存**探索性事后K4筛选**：只从EOS完成回答中，按原采样顺序取首个有正负奖励的四元组，得到26题/104条（15乘法、6积和、5积差；50正、54负）。SFT取26条真实正例，DPO取26对真实正负例，RL取同104条精确token轨迹；未合格22题不参与更新。该规则在看到训练候选截断后确定，不能冒称原预注册成功；dev/hold/keep未参与选组。见[派生血缘](evidence/2026-12-11-algorithms/v3_complete4_selection.json)与[逐行独立审计](evidence/2026-12-11-algorithms/v3_final_report.json)。

### 实际训练有效性与非训练题保持

每格为**严格最终标记正确数/题数（相对base新增/丢失）**；不是训练loss或子串命中。未选22题经过采样筛选，不是盲测；其余dev/hold/keep与训练题按算式语义隔离。相同净分也可能发生逐题替换。

| 算法 / 更新方式 | 训练seen26 | 未选候选22 | dev16 | hold32 | keep12 |
|---|---:|---:|---:|---:|---:|
| base（未训练） | 10/26 | 1/22 | 6/16 | 5/32 | 12/12 |
| SFT / MeZO | 16/26（+7/−1） | 2/22（+1/−0） | 6/16（+0/−0） | 12/32（+7/−0） | 12/12（+0/−0） |
| DPO / MeZO | 4/26（+2/−8） | 2/22（+2/−1） | 3/16（+0/−3） | 6/32（+5/−4） | 12/12（+0/−0） |
| GRPO / MeZO | 11/26（+2/−1） | 1/22（+0/−0） | 6/16（+0/−0） | 5/32（+0/−0） | 12/12（+0/−0） |
| GSPO / MeZO | 11/26（+2/−1） | 1/22（+0/−0） | 6/16（+0/−0） | 6/32（+1/−0） | 12/12（+0/−0） |
| LUSPO / MeZO | 10/26（+2/−2） | 1/22（+0/−0） | 6/16（+0/−0） | 6/32（+1/−0） | 12/12（+0/−0） |
| SFT / 反传 | 22/26（+12/−0） | 8/22（+7/−0） | 8/16（+3/−1） | 17/32（+13/−1） | 12/12（+0/−0） |
| DPO / 反传 | 22/26（+13/−1） | 7/22（+6/−0） | 7/16（+2/−1） | 19/32（+14/−0） | 11/12（+0/−1） |
| GRPO / 反传 | 10/26（+6/−6） | 6/22（+6/−1） | 3/16（+2/−5） | 8/32（+6/−3） | 10/12（+0/−2） |
| GSPO / 反传 | 0/26（+0/−10） | 0/22（+0/−1） | 0/16（+0/−6） | 0/32（+0/−5） | 3/12（+0/−9） |
| LUSPO / 反传 | 2/26（+0/−8） | 3/22（+3/−1） | 1/16（+1/−6） | 3/32（+2/−4） | 7/12（+0/−5） |

日志的旧judge及较宽格式命中不用于严格主表：base seen旧judge18/26、严格10/26，dev8/16与6/16，hold10/32与5/32。独立逐题审阅确认这8/2/5条差异均为**已正常结束、算式结果正确但没有Answer/boxed标记的裸等式**（例如`661 * 94 = 62134`）；它们是格式未遵循，不能称作算术答错或训练后“新学会算术”。base未选候选额外1条旧judge命中则来自截断回答中的中间值；16条差异样本及判定理由见[格式审计](evidence/2026-12-11-algorithms/v3_base_format_audit.json)。`solid`在严格正确之外要求正常stop且非复读：本批除反传GRPO keep严格10/12、solid9/12外，其余strict与solid相同。严格/g-l变化同时包含格式、生成长度和计算能力影响，不能独立等同纯解题能力变化。完整文本、旧judge和分家族结果仍保留在[配对生成](evidence/2026-12-11-algorithms/paired_algorithms_v3_complete4.json)和[严格报告](evidence/2026-12-11-algorithms/v3_final_report.json)。

### 低资源与实际成本（同次checkpoint采样）

GPU为WDDM训练进程归属的专用/共享峰值，不是物理驻留；RAM为工作集而非系统总需求，二者不能相加。采样约1秒加查询开销，可能漏短峰。V3采样器已退出后才启动训练，没有seed1常驻parent模型的问题。训练区间、进程墙钟和生成评测分别计时，不混作端到端速度。

| 算法 / 更新方式 | 更新步数 | 训练秒 / 进程墙钟秒 | GPU专用/共享GiB | RAM GiB | 全108题截断/复读 | 生成评测秒 |
|---|---:|---:|---:|---:|---:|---:|
| base（未训练） | — | — | — | — | 51/0 | 328.3 |
| SFT / MeZO | 400 | 171.400 / 186.0 | 2.883/0.084 | 2.160 | 33/0 | 277.8 |
| DPO / MeZO | 80 | 63.000 / 79.0 | 2.488/0.084 | 2.073 | 72/0 | 426.8 |
| GRPO / MeZO | 80 | 96.800 / 115.5 | 2.488/0.084 | 2.101 | 52/0 | 332.6 |
| GSPO / MeZO | 80 | 96.300 / 114.4 | 2.488/0.084 | 2.090 | 51/0 | 333.1 |
| LUSPO / MeZO | 80 | 98.600 / 117.7 | 2.488/0.084 | 2.092 | 51/0 | 325.9 |
| SFT / 反传 | 160 | 24.127 / 38.5 | 2.975/0.084 | 2.305 | 16/0 | 257.4 |
| DPO / 反传 | 80 | 24.000 / 40.1 | 3.535/0.084 | 2.232 | 19/0 | 301.3 |
| GRPO / 反传 | 80 | 47.492 / 60.5 | 2.992/0.084 | 2.250 | 30/2 | 356.5 |
| GSPO / 反传 | 80 | 47.598 / 60.6 | 2.992/0.084 | 2.248 | 87/3 | 489.6 |
| LUSPO / 反传 | 80 | 47.673 / 60.7 | 2.992/0.084 | 2.249 | 41/5 | 301.2 |

另有原始采样994.321秒，十一臂生成合计3730.5秒，稀疏曲线评测额外计。某次`--help`检查误触发了一个额外模型加载/敏感性探针，发现后取消，没有生成512-token结果；与主生成短暂重叠，故生成计时不是严格速度基准。训练资源/训练计时在此之前完成，未受该探针重叠影响。未验证512-token准确率，不从当前128-token结果推断无限预算能力。逐run的[manifest、CSV和原生meta](evidence/2026-12-11-algorithms/runs_v3_complete4/)全部保留。

### 相近效果时间：本批未测到满足组合门槛的点

[事先固定的门槛](evidence/2026-12-11-algorithms/v3_complete4_target_plan.json)为seen≥23/26（沿用87.5%并向上取整）、dev比同批base至少+1（≥7/16）、keep不低于base（12/12），仅seen/dev/keep选点，hold与未选候选不参与。如下为已保存的稀疏点，**不是连续首次达标时间**。三元组是seen/dev/keep正确数，分母26/16/12。

| 算法 / 更新方式 | 已测步：seen/dev/keep（累计秒） | 已测达标结论 |
|---|---|---|
| SFT / MeZO | 80步：15/6/12（29.5717秒）；400步：16/6/12（171.4000秒） | 已测点未达；点间未知 |
| DPO / MeZO | 40步：6/3/12（30.8228秒）；80步：4/3/12（63.0000秒） | 已测点未达；点间未知 |
| GRPO / MeZO | 40步：10/6/12（48.1205秒）；80步：11/6/12（96.8000秒） | 已测点未达；点间未知 |
| GSPO / MeZO | 40步：8/5/12（47.9826秒）；80步：11/6/12（96.3000秒） | 已测点未达；点间未知 |
| LUSPO / MeZO | 40步：9/6/12（48.9744秒）；80步：10/6/12（98.6000秒） | 已测点未达；点间未知 |
| SFT / 反传 | 40步：22/9/12（5.5000秒）；160步：22/8/12（24.1270秒） | 已测点未达；点间未知 |
| DPO / 反传 | 80步：22/7/11（24.0000秒） | 仅终点未达；此前状态未知 |
| GRPO / 反传 | 80步：10/3/10（47.4916秒） | 仅终点未达；此前状态未知 |
| GSPO / 反传 | 80步：0/0/3（47.5976秒） | 仅终点未达；此前状态未知 |
| LUSPO / 反传 | 80步：2/1/7（47.6734秒） | 仅终点未达；此前状态未知 |

中点MeZO为实际逐step毫秒日志之和（不含加载及额外检查）；中点反传SFT由0.1秒精度日志求和，约±2秒舍入边界；终点为原生训练区间，口径比纯update稍宽。没有任何已测点同时满足全部门槛，所以**本批没有可报告的同门槛达标速度比**；不能拿24秒和171秒直接称等效果加速。见[中点生成](evidence/2026-12-11-algorithms/paired_v3_curve.json)、[曲线摘要](evidence/2026-12-11-algorithms/v3_curve_summary.json)、[独立曲线复核](evidence/2026-12-11-algorithms/v3_curve_final_report.json)。

本批限制：单模型/seed，EOS过滤产生家族与长度选择偏差，短budget对复合题有显著地板；MeZO与反传预算、old-policy重取周期、采样温度/top-p校正均未完全对齐。反传GSPO在当前任务和配方下观察到严重退化，但不能推断算法普遍无效；同样简单保持题满分也不能证明完全无害。所有成功、失败、原K8零组和派生K4成绩均保留。

<!-- budget512-fixed-checkpoints:start -->
### 固定 checkpoint：128 与 512-token 预算敏感性（不训练、不选点）

在同一 V3 checkpoint、同一 dev/hold 题和同一 think-off 贪心协议下，只把最大新 token 从 128 提至 512；这是固定权重的生成预算诊断，不是训练后提分。strict按最终答案标记判定，括号是逐题新增/丢失。它测量的是生成预算影响，不能解释为纯算术正确率。

| checkpoint | dev16 strict：128 → 512 | hold32 strict：128 → 512 | 512截断数：dev / hold | 512重复数：dev / hold | 生成秒：dev / hold |
|---|---|---|---:|---:|---:|
| base（未训练） | 6/16 → 11/16（+5/−0） | 5/32 → 20/32（+15/−0） | 1/16 / 2/32 | 0/16 / 0/32 | 101.4 / 268.6 |
| SFT / MeZO | 6/16 → 10/16（+4/−0） | 12/32 → 19/32（+7/−0） | 1/16 / 2/32 | 0/16 / 0/32 | 101.5 / 185.8 |
| DPO / MeZO | 3/16 → 11/16（+8/−0） | 6/32 → 23/32（+17/−0） | 1/16 / 1/32 | 0/16 / 0/32 | 155.8 / 326.7 |
| GRPO / MeZO | 6/16 → 9/16（+3/−0） | 5/32 → 19/32（+14/−0） | 1/16 / 4/32 | 0/16 / 0/32 | 109.7 / 294.4 |
| GSPO / MeZO | 6/16 → 10/16（+4/−0） | 6/32 → 17/32（+11/−0） | 2/16 / 2/32 | 0/16 / 0/32 | 109.3 / 271.2 |
| LUSPO / MeZO | 6/16 → 10/16（+4/−0） | 6/32 → 20/32（+14/−0） | 1/16 / 3/32 | 0/16 / 0/32 | 108.5 / 287.3 |
| SFT / 反传 | 8/16 → 8/16（+0/−0） | 17/32 → 18/32（+1/−0） | 1/16 / 2/32 | 0/16 / 0/32 | 67.3 / 142.7 |
| DPO / 反传 | 7/16 → 10/16（+3/−0） | 19/32 → 25/32（+6/−0） | 1/16 / 0/32 | 0/16 / 0/32 | 82.1 / 149.8 |
| GRPO / 反传 | 3/16 → 8/16（+5/−0） | 8/32 → 15/32（+7/−0） | 0/16 / 1/32 | 0/16 / 0/32 | 91.0 / 156.8 |
| GSPO / 反传 | 0/16 → 0/16（+0/−0） | 0/32 → 0/32（+0/−0） | 8/16 / 13/32 | 1/16 / 2/32 | 229.9 / 406.4 |
| LUSPO / 反传 | 1/16 → 3/16（+2/−0） | 3/32 → 6/32（+3/−0） | 2/16 / 2/32 | 1/16 / 1/32 | 115.9 / 152.7 |

独立 CPU 重判覆盖 11 个 checkpoint 的 1056 条 128/512 成对生成；base复测一致，逐题差异、token前缀和停止状态见[审计报告](evidence/2026-12-11-algorithms/v3_budget512_verification.json)及[核验器](evidence/2026-12-11-algorithms/verify_v3_budget512.py)。预算从128升至512后，base hold由5/32变20/32，MeZO DPO由6/32变23/32；反传 GSPO 在两个预算下 dev / hold 均为0分并有大量截断/复读。所有方法各有不同程度预算敏感性，因此不能把128-token的原始绝对分数当作未截断能力，也不能把预算增加带来的差额记作训练进步。

该表仍来自单模型、单训练seed与已经开发过的dev/hold题；512-token评测只用于诊断，不参与 V3 或后续 V4 checkpoint 选择。128与512的题数、得分和计时分别报告，不合并。
<!-- budget512-fixed-checkpoints:end -->

## 第二批八组真实数据：十臂成绩、资源与相近效果时间

第一批单mixed组成绩全部保留；本批用预注册48训练候选×8真实采样，得到8个完整mixed组、64条轨迹（7乘法1加法，无减法入训）。SFT用8个真实正例，DPO用8对真实正负例，RL用同64条精确token轨迹。seen是进入更新的8题；未选40题采过样，不能称盲测；dev12/hold24与训练题互斥。原保持12题与hold有一处14×15重复，保留原题单、评测前派生keep11去重，无替换题。全部使用Qwen3.5-0.8B/HF/BF16、r4/α8/seed0，最终单条贪心64token。

| 目标 | 更新方式 | seen/8 (g/l) | 未选候选/40 (g/l) | dev/12 (g/l) | hold/24 (g/l) | keep/11 (g/l) | 步数 | 训练秒 / 进程墙钟秒 | GPU专用/共享GiB | RAM GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 未训练 | 7/8 | 37/40 | 9/12 | 19/24 | 11/11 | — | — | — | — |
| SFT | MeZO | 8/8 (+1/−0) | 37/40 (+0/−0) | 9/12 (+0/−0) | 21/24 (+2/−0) | 11/11 (+0/−0) | 400 | 180.100 / 194.7 | 3.047/0.084 | 2.164 |
| DPO | MeZO | 8/8 (+1/−0) | 37/40 (+0/−0) | 10/12 (+1/−0) | 19/24 (+0/−0) | 11/11 (+0/−0) | 80 | 63.800 / 78.5 | 2.488/0.084 | 2.101 |
| GRPO | MeZO | 7/8 (+0/−0) | 37/40 (+0/−0) | 10/12 (+1/−0) | 19/24 (+0/−0) | 11/11 (+0/−0) | 80 | 164.000 / 180.8 | 2.488/0.084 | 2.092 |
| GSPO | MeZO | 7/8 (+0/−0) | 37/40 (+0/−0) | 9/12 (+0/−0) | 19/24 (+0/−0) | 11/11 (+0/−0) | 80 | 164.300 / 181.3 | 2.488/0.084 | 2.084 |
| LUSPO | MeZO | 7/8 (+0/−0) | 37/40 (+0/−0) | 9/12 (+0/−0) | 19/24 (+0/−0) | 11/11 (+0/−0) | 80 | 165.000 / 182.0 | 2.488/0.084 | 2.101 |
| SFT | 反传 | 8/8 (+1/−0) | 35/40 (+0/−2) | 10/12 (+1/−0) | 24/24 (+5/−0) | 11/11 (+0/−0) | 160 | 23.702 / 38.0 | 2.211/0.084 | 2.309 |
| DPO | 反传 | 8/8 (+1/−0) | 30/40 (+0/−7) | 6/12 (+0/−3) | 16/24 (+1/−4) | 10/11 (+0/−1) | 80 | 23.447 / 38.1 | 2.436/0.084 | 2.231 |
| GRPO | 反传 | 8/8 (+1/−0) | 27/40 (+0/−10) | 7/12 (+1/−3) | 18/24 (+2/−3) | 10/11 (+0/−1) | 80 | 92.329 / 104.0 | 2.051/0.084 | 2.247 |
| GSPO | 反传 | 8/8 (+1/−0) | 27/40 (+0/−10) | 7/12 (+1/−3) | 18/24 (+2/−3) | 10/11 (+0/−1) | 80 | 92.917 / 104.7 | 2.051/0.084 | 2.246 |
| LUSPO | 反传 | 7/8 (+1/−1) | 28/40 (+0/−9) | 7/12 (+1/−3) | 18/24 (+2/−3) | 9/11 (+0/−2) | 80 | 93.102 / 106.0 | 2.051/0.084 | 2.247 |

第二批用48个预注册训练候选、每题8次采样；仅8个完整mixed组（64条轨迹、7个乘法组和1个加法组、无减法组）进入训练。表内g/l是逐题相对base的新增/丢失，不是净增。本批原保持12题与hold有一道14×15语义重复，原题单不删不改，另派生keep11供评测。候选40题在采样筛选时已观察，不是盲测；dev12/hold24按题面及交换操作数检查与训练分开，keep为未训练简单事实/运算，但覆盖偏易。

反传SFT hold+5/-0但未选训练候选有2题丢失；DPO/RL出现hold损失与复读/截断，不因seen接近满分称无害。选择mixed组带来明显分布偏置（7 mul、1 add、0 sub），只代表本微试验的reward-adaptive训练数据构造，不代表目标自然分布。


### 接近开发效果时的真实用时（预先固定门槛）

门槛在观察V2分数前[预注册](evidence/2026-12-11-algorithms/time_to_target_plan.json)：seen≥7/8、dev比同批base至少+1（即≥10/12）、keep≥base（11/11）。hold未参与checkpoint选择；这只是小开发门槛，不是统计显著性或整体同质量证明。只评保存的稀疏中点和终点，未连续监测；没有中点的反传DPO/RL不能补造首次达标时间。

| 目标 / 方法 | 已评checkpoint | 最早已测达标点 | 累计训练时间及边界 |
|---|---|---|---|
| mezo_sft | 80, 400 | step80：seen8/8、dev10/12、keep11/11 | 31.1815秒；update逐步毫秒日志求和（不含检查/加载） |
| mezo_dpo | 40, 80 | step40：seen8/8、dev10/12、keep11/11 | 31.3793秒；update逐步毫秒日志求和（不含检查/加载） |
| mezo_grpo | 40, 80 | step40：seen7/8、dev10/12、keep11/11 | 81.5792秒；update逐步毫秒日志求和（不含检查/加载） |
| mezo_gspo | 40, 80 | 已测点均未达标；点间是否达标未知 | 不估算、不按比例插值 |
| mezo_luspo | 40, 80 | step40：seen7/8、dev10/12、keep11/11 | 81.9520秒；update逐步毫秒日志求和（不含检查/加载） |
| backward_sft | 40, 160 | step40：seen8/8、dev10/12、keep11/11 | 4.7000秒；0.1秒精度步日志求和，粗计时约±2秒 |
| backward_dpo | 80 | 仅终点未达标；首次达到时间未知 | 不估算、不按比例插值 |
| backward_grpo | 80 | 仅终点未达标；首次达到时间未知 | 不估算、不按比例插值 |
| backward_gspo | 80 | 仅终点未达标；首次达到时间未知 | 不估算、不按比例插值 |
| backward_luspo | 80 | 仅终点未达标；首次达到时间未知 | 不估算、不按比例插值 |

时间曲线见[实际checkpoint列表](evidence/2026-12-11-algorithms/curve_plan.json)、[完整生成](evidence/2026-12-11-algorithms/paired_curve.json)、[曲线汇总](evidence/2026-12-11-algorithms/curve_summary.json)。反传SFT step40与MeZO SFT step80、DPO step40均为8/8、10/12、11/11；其已测update用时约4.7（粗日志）与31.1815、31.3793秒。只称该开发门槛下的成本，不能按这些秒数给总体算法加速比。终点原生训练时间含更多循环检查，和中点纯update求和不完全同边界；加载、采样88.723秒及评测另计。

**第二seed重采样复验已完成**：完全复用冻结train/dev/hold/keep题面，重新采384条轨迹。奖励筛选得12个mixed组/96条（10 mul、2 add、0 sub）；seed0入选8组中7组重复，另5组新增，seen/unselected分母由8/40变为12/36。故这是同题集重采样+训练seed复验，不是固定训练轨迹的纯optimizer seed方差。下表仅用完全相同dev/hold/keep题比较两次独立结果；不是显著性检验。

| 算法 / 方式 | dev12 seed0/1 | hold24 seed0/1 | keep11 seed0/1 | seed1训练秒 | seed1 child专用GPU GiB | seed1 child RAM GiB |
|---|---:|---:|---:|---:|---:|---:|
| base | 9/9 | 19/19 | 11/11 | — | — | — |
| SFT / MeZO | 9/10 | 21/20 | 11/11 | 178.2 | 2.797 | 2.138 |
| DPO / MeZO | 10/10 | 19/20 | 11/11 | 65.0 | 2.488 | 2.072 |
| GRPO / MeZO | 10/10 | 19/19 | 11/11 | 165.9 | 2.488 | 2.072 |
| GSPO / MeZO | 9/10 | 19/19 | 11/11 | 166.2 | 2.488 | 2.090 |
| LUSPO / MeZO | 9/10 | 19/19 | 11/11 | 166.8 | 2.488 | 2.092 |
| SFT / 反传 | 10/10 | 24/23 | 11/11 | 24.306 | 2.387 | 2.308 |
| DPO / 反传 | 6/8 | 16/18 | 10/10 | 23.534 | 2.451 | 2.232 |
| GRPO / 反传 | 7/6 | 18/20 | 10/10 | 94.449 | 2.053 | 2.246 |
| GSPO / 反传 | 7/6 | 18/20 | 10/10 | 93.698 | 2.053 | 2.246 |
| LUSPO / 反传 | 7/6 | 18/19 | 9/10 | 93.630 | 2.053 | 2.245 |

两seed大体方向：MeZO DPO两次dev均10/12，MeZO GRPO两次dev均10/12且hold19/24；反传SFT dev两次10/12、hold至少23/24。反传DPO/RL在两seed中dev和/或keep均有损失；这是同题可重复的警讯，不是两seed总体排名。**资源口径不可跨seed直接比较**：seed1父进程在训练子进程运行时仍驻留sampler模型，CSV child PID峰值不含parent，不代表整卡总需求。训练秒和child RAM也不能解释为整体pipeline成本，另有采样/评测时间。

Seed1预设门槛seen≥11/12、dev≥10/12、keep≥11/11。保存的离散点最早达标：MeZO SFT step80 30.9102秒，MeZO DPO step80 65.0秒，反传SFT step40约5.6秒（每step时间只记到0.1秒，累计粗误差约±2秒）；其它已测中点未达，BP DPO/RL仅终点，早期是否曾达标未知。严格证据与限制见[seed1完整实测记录](evidence/2026-12-11-algorithms/seed1_progress.md)与[跨seed配对统计](evidence/2026-12-11-algorithms/seed0_seed1_comparison.log)。独立seed1重判及中点curve核验均pass。



输出质量与额外成本也保留：每臂95题，base/MeZO五臂/反传SFT与DPO均0截断、0退化；反传GRPO与GSPO各3截断/3退化，LUSPO为17截断/11退化。base及各MeZO/SFT/DPO臂生成各约28–29秒，反传GRPO/GSPO约35秒、LUSPO70秒。原始采样88.723秒、这些配对评测和checkpoint曲线评测都另计，不能仅以训练区间宣称端到端高效。

## 五目标 × 两种优化器的实际微测成绩（追加，不覆盖历史）

本轮已实际运行全部十个直接组合，反传GSPO不再停留在未接入。统一Qwen3.5-0.8B/HF/BF16、r4/α8、seed0；仅1组真实mixed训练轨迹，SFT正例1条、DPO1对、RL4条。seen是实际训练1题（base已会），U11是采样后未选候选、非盲测；D4开发、H8未见同任务、K8独立简单保持题。严格最终标记成绩与资源如下：

| 算法 | 方式 | seen/1 | U11 | D4 | H8 | K8 | 训练步 | 训练秒 | GPU专用/共享GiB | RAM GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 未训练 | 1 | 0 | 1 | 0 | 7 | — | — | — | — |
| SFT | MeZO | 1 | 0 | 1 | 0 | 7 | 200 | 112.0 | 2.596/.084 | 2.110 |
| DPO | MeZO | 1 | 0 | 1 | 0 | 7 | 40 | 35.6 | 2.488/.084 | 2.071 |
| GRPO | MeZO | 0 | 0 | 1 | 0 | 7 | 40 | 50.8 | 2.488/.084 | 2.073 |
| GSPO | MeZO | 1 | 0 | 1 | 0 | 7 | 40 | 49.8 | 2.488/.084 | 2.070 |
| LUSPO | MeZO | 1 | 0 | 1 | 0 | 7 | 40 | 51.7 | 2.488/.084 | 2.071 |
| SFT | 反传 | 1 | 2 | 1 | 2 | 8 | 40 | 6.067 | 2.211/.084 | 2.308 |
| DPO | 反传 | 1 | 0 | 1 | 2 | 8 | 40 | 11.460 | 2.360/.084 | 2.231 |
| GRPO | 反传 | 0 | 0 | 0 | 1 | 8 | 40 | 22.889 | 2.051/.084 | 2.244 |
| GSPO | 反传 | 0 | 0 | 0 | 1 | 8 | 40 | 22.828 | 2.051/.084 | 2.245 |
| LUSPO | 反传 | 0 | 0 | 0 | 1 | 8 | 40 | 22.863 | 2.051/.084 | 2.245 |

**不把微测冒充“全部算法已获总体结论”**：H8基线0分有地板效应；K8基线旧judge8/8、严格标记7/8，增加1题可能是格式而非算力；seen基线1/1不是新学会。反传RL丢失seen和dev并有复读/截断，不能因K8保持就称无害。MeZO/BP预算不等，RL的old策略缓存周期也不同，不能将上述时间直接相除称同效果加速。无增益和失败行均保留。

独立CPU重判48条采样、352条生成，核10run与349条资源样本通过；详见[完整证据](evidence/2026-12-11-algorithms/README.md)、[逐题生成](evidence/2026-12-11-algorithms/paired_algorithms.json)、[汇总](evidence/2026-12-11-algorithms/summary.json)。BaseRSI的另一路推进是[teacher准入](evidence/2026-12-11-algorithms/harness_dev.json)：固定通用乘法procedure、不含题答案，base与teacher均1/4，拒绝内化；保留此失败而不贴成DPO/RL成绩。第一批较低难度梯度也已完成：base6/12，MeZO SFT/DPO/GRPO/GSPO/LUSPO为5/4/6/4/4，反传为7/4/1/1/1，均按严格最终标记核对。该表用于揭示退化，不调checkpoint。第二批预注册48训练候选、每题8采样，已得到8个mixed组（64条真实完整轨迹，7乘法1加法），并保留全部384条原始采样；减法全对而不入训练。原hold/keep有一处14×15语义重复，保留原计划另派生keep11并记录，不补题。第二批十臂训练、配对评测和稀疏时间曲线已完成，详见前面的完整表；两次重采样的十臂训练、逐题hold/keep配对评测和稀疏时间曲线已完成；seed0与seed1结果见前述表格及[seed1详细审计](evidence/2026-12-11-algorithms/seed1_progress.md)。两个seed在固定hold/keep上的趋势可描述性比较，但seed-selected训练组不同，不能做seen/unselected平均或纯优化器方差结论。由于仍只有一个小模型/两次采样seed/短算术任务，未声称全部算法总体优劣已最终确定。

## 完整训练算法 × 训练方式总表（补充，不删原条目）

SFT / DPO / GRPO / GSPO / LUSPO是五种训练目标，MeZO零阶和反向传播是两种通用更新方式，共十个直接组合。BaseRSI/ReKey是另一个内化框架/编辑算法，本地实现为激活回归变体。为保留查阅完整性，下列原15格和auto路由均保留；四种BaseRSI偏好/RL格解释为不直接适用现有目标，而非隐藏或删掉缺项。当前十个通用组合均已完成真实短算术微测，资源/效果见新增完整表；不代表总体性能已充分测量。

这里把你要看的四项分开：**低资源**看GPU专用/共享峰值和RAM；**有效性**看训练数据的拟合与同任务生成；**无害性/能力保持**看未参与该次训练的题集相对配对base的逐题变化；**高效性**看达到接近任务效果时的训练用时，并同时列出能力保持差异。未训练题不是“空数据训练”，留出题分数也不是训练集正确率。

### 最新四维对照：第三批复合算术实测（十种组合）

下表统一为Qwen3.5-0.8B / HF / BF16、RTX 4090 48 GiB、seed0；MeZO与反传均为真实训练，参数、采样和筛选边界见[第三批完整记录](evidence/2026-12-11-algorithms/README.md)。`seen`是被选入训练的26题；`dev/hold/keep`均以同批base为参照（base分别为6/16、5/32、12/12）。括号`+x/−y`表示相对base新答对/原本答对而丢失的题数。`未选22`来自训练候选采样和筛选，**不是盲测**；只有dev/hold/keep是分开的非训练题。所有答案分数用严格最终答案标记口径，格式未遵循不计正确；不能直接等同纯算术能力。

| 目标 / 更新方式 | 训练集有效性：seen /26 | 非训练题保持：dev /16；hold /32；keep /12 | 用时：训练秒（步数） | 低资源：GPU专用/共享 GiB；RAM GiB | 四项合看（仅限本批配置） |
|---|---:|---|---:|---|---|
| SFT / MeZO | 16（+7/−1） | 6（+0/−0）；12（+7/−0）；12（+0/−0） | 171.400（400） | 2.883/.084；2.160 | hold提分明显、keep持平；seen未满分且dev没增益；离联合门槛仍远 |
| DPO / MeZO | 4（+2/−8） | 3（+0/−3）；6（+5/−4）；12（+0/−0） | 63.000（80） | 2.488/.084；2.073 | seen明显回退，dev丢3题；hold净增不代表无害 |
| GRPO / MeZO | 11（+2/−1） | 6（+0/−0）；5（+0/−0）；12（+0/−0） | 96.800（80） | 2.488/.084；2.101 | seen小幅提升，三项保持集未见提升或损失；未达到seen高分门槛 |
| GSPO / MeZO | 11（+2/−1） | 6（+0/−0）；6（+1/−0）；12（+0/−0） | 96.300（80） | 2.488/.084；2.090 | hold仅多答1题；dev/keep持平，尚未达到联合门槛 |
| LUSPO / MeZO | 10（+2/−2） | 6（+0/−0）；6（+1/−0）；12（+0/−0） | 98.600（80） | 2.488/.084；2.092 | seen无净增，hold多答1题；dev/keep持平 |
| SFT / 反传 | 22（+12/−0） | 8（+3/−1）；17（+13/−1）；12（+0/−0） | 24.127（160） | 2.975/.084；2.305 | 本批seen与反传DPO并列最高且训练用时较短；dev/hold仍各有1题回退，未达预设联合门槛 |
| DPO / 反传 | 22（+13/−1） | 7（+2/−1）；19（+14/−0）；11（+0/−1） | 24.000（80） | 3.535/.084；2.232 | seen/hold高分，但keep丢1题、dev也有回退；不能称无害 |
| GRPO / 反传 | 10（+6/−6） | 3（+2/−5）；8（+6/−3）；10（+0/−2） | 47.492（80） | 2.992/.084；2.250 | seen净变化为0，dev/hold/keep均出现损失；不满足保持要求 |
| GSPO / 反传 | 0（+0/−10） | 0（+0/−6）；0（+0/−5）；3（+0/−9） | 47.598（80） | 2.992/.084；2.248 | 本配置严重退化，列出失败以避免只展示成功路径 |
| LUSPO / 反传 | 2（+0/−8） | 1（+1/−6）；3（+2/−4）；7（+0/−5） | 47.673（80） | 2.992/.084；2.249 | seen和保持集均有明显回退；本配置不宜当作推荐方案 |

**读表结论（不作跨算法普遍排名）**：本批没有任何一行同时达到事先设定的seen≥23/26、dev≥7/16、keep≥12/12门槛，所以没有“同等训练效果下最快”的有效比较。反传SFT在本任务上得到较高seen和较短训练区间，但dev、hold仍有各1题丢失；这只是值得继续复测的候选，不是已证明无害的最佳方案。MeZO几种RL更新资源峰值低且接近，但在本配置下seen增益有限；反传RL损失明显。GPU数字是WDDM进程归属采样峰值，不是物理显存精确驻留，RAM为进程工作集；两者不应相加。训练秒不含加载、采样和生成评测，也不代表连续首次达标时间。该批由事后EOS完整K4筛选而来、单seed、单小模型；原K8零合格组及失败/退化记录均保留，不能宣称方法总体结论。另见[完整成绩、资源表和时间曲线](evidence/2026-12-11-algorithms/README.md)。

### 全组合覆盖与已有测量入口

| 训练算法 | 训练方式 | 实现 / 实测状态 | 训练数据与有效性证据 | 未参与训练题的能力保持 | GPU专用 / 共享峰值；RAM | 训练时间 / 可比性 |
|---|---|---|---|---|---|---|
| SFT | MeZO | 已实现、已测 | 0.8B I62、全答案CE与ID20；多种批处理/扰动均保留在下表 | M60 / S4配对；有增益也有逐题丢失 | 新exact：6.21 / .084 → 分块3.37 / .084 GiB；RAM2.077 GiB | 1217.1 / 1333.1秒；最终权重相同；另保留历史配置 |
| SFT | 反向传播 | 已实现、已测 | I62；r4全token与历史r16选择token分别列出；ID20均20/20 | 新r4 M60 22→24，S4最终9→6 | r4：2.57 / .084；RAM2.301 GiB；历史r16：3.70 / .08、RAM2.29 | r4 19.15秒；历史r16 18.85秒；不同目标/通道不可合并 |
| SFT类内化 | BaseRSI | 专用实现、已测 | I62问题＋teacher entry；rank64无约束 / rank16清洁null32均列出 | 新rank16 M60 22→25；S4最终9→2；未通过保持 | r16：3.41 / .084、RAM2.268；r64：4.08 / .08、RAM2.27 GiB | 456.8 / 367.8秒；ID20分别17 / 20，不是同效果对照 |
| DPO | MeZO | 已实现、已测诊断配置；补资源微测 | MATH-v3两对偏好；优化margin不能代替生成有效性 | M10 5→3；S4旧hit21→13 | **5.94 / .0843；RAM2.862 GiB**（40步独立复测，checkpoint SHA相同） | 原评分训练31.8秒；资源复测35.1秒/进程81.8秒；与反传EOS编码不同 |
| DPO | 反向传播 | 已实现、已测 | 同两对偏好，chosen NLL=1；M10仅保持5/10，无净增 | M10 5→5；S4旧hit21→1 | 20.84 / .08；RAM2.24 GiB（独立资源复测） | 10.651秒 / 40步；不能当成与MeZO同效果加速比 |
| DPO | BaseRSI | **不直接适用；不是通用优化器缺一格** | 当前回归器无参考策略与log-sigmoid偏好目标；负gap不是DPO | 可研究偏好引导teacher再内化，须独立命名验收 | 组合管线未测；不可挪用BP/MeZO资源 | 本次无答案teacher procedure准入失败，保留失败记录 |
| GRPO | MeZO | 已实现、已测历史RL | 大模型S9单题4轨迹；训练题生成复测缺失 | A12 solid10→10；S4旧hit29→31；S9留出11→8 | 41.26 / 7.82；RAM9.32 GiB（独立复测） | 246.8秒 / 8步；不含采样与评测 |
| GRPO | 反向传播 | **已实现、两批真实微测完成** | 单组4轨迹和第二批8组64轨迹；第二批80更新 | 第二批seen8/8、dev7/12、hold18/24、keep10/11；未选40丢10题 | **2.051/.084；RAM2.247 GiB**（第二批） | **92.329秒训练/104.0秒进程**；第一批数值另保留 |
| GRPO | BaseRSI | **不直接适用；需另设计策略内化管线** | 正响应回归不含GRPO的组优势、ratio、clip及归一化，不冒称原算法 | 已有BaseRSI独立内化成绩保留；本次procedure teacher与base均1/4，拒绝内化 | 该组合未测，不表示一般不能结合 | 先验收teacher/harness或训练teacher，再单计内化阶段成本 |
| GSPO | MeZO | 已实现、已测历史RL | 同S9单题4轨迹；序列分母修复配置 | A12 solid11→9；S4旧hit30→32；S9留出11→7 | 41.48 / 7.95；RAM10.21 GiB（独立复测） | 239.9秒 / 8步；S4/A12是独立配对base |
| GSPO | 反向传播 | **本轮接通入口，两批真实微测完成** | sequence ratio、KL/旧策略/元数据已验证；第二批80更新 | 第二批seen8/8、dev7/12、hold18/24、keep10/11；未选40丢10题 | **2.051/.084；RAM2.246 GiB**（第二批） | **92.917秒训练/104.7秒进程**；不能外推长推理 |
| GSPO | BaseRSI | **不直接适用；需另设计策略内化管线** | 正响应回归不含GSPO的组优势、ratio、clip及归一化，不冒称原算法 | 已有BaseRSI独立内化成绩保留；本次procedure teacher与base均1/4，拒绝内化 | 该组合未测，不表示一般不能结合 | 先验收teacher/harness或训练teacher，再单计内化阶段成本 |
| LUSPO | MeZO | 已实现、已测历史RL | 同S9单题4轨迹；序列级ratio、按序列数归一 | A12 solid10→10；S4旧hit29→30；S9留出11→9 | 41.29 / 7.79；RAM9.27 GiB（独立复测） | 247.8秒 / 8步；不能只看A12认定整体无害 |
| LUSPO | 反向传播 | **已实现、两批真实微测完成** | sequence ratio与token sum/sequence count；第二批80更新 | 第二批seen7/8（+1/−1）、dev7/12（+1/−3）、hold18/24（+2/−3；solid17）、keep9/11（+0/−2） | **2.051/.084；RAM2.247 GiB**（第二批） | **93.102秒训练/106.0秒进程**；已观察到遗忘，不只报训练成功 |
| LUSPO | BaseRSI | **不直接适用；需另设计策略内化管线** | 正响应回归不含LUSPO的组优势、ratio、clip及归一化，不冒称原算法 | 已有BaseRSI独立内化成绩保留；本次procedure teacher与base均1/4，拒绝内化 | 该组合未测，不表示一般不能结合 | 先验收teacher/harness或训练teacher，再单计内化阶段成本 |
| auto（路由，非单一目标） | 按组派发 | 已有流程；无独立统一资源实测 | 按全对/混合/截断/全错分组路由；有效性归实际SFT/DPO/RL | 必须汇总各训练阶段及配对保持，不能只报路由成功 | 不能挪用单阶段峰值作整条管线结果 | 需包含采样、造数据、串行训练和评测；当前未有完整可比数值 |

实现依据为[算法注册表](algos.py)和[BaseRSI入口](basersi/inner.py)。DPO的M10是训练任务开发评测，其与两对训练prompt的交集未在这里独立审计，不能据此称未见题泛化或无害；S4才是另列的能力保持读数。0.8B与历史大模型行使用不同模型/精度/题集，**跨组不能直接排名**；以上是完整索引，下面和原表保留各配置与证据。GPU数值是WDDM进程归属峰值，不是精确物理驻留显存；共享显存可能与RAM重叠，不能相加。

### 0.8B同任务实测：每个配置同时看资源、学习、保持与时间

环境：Windows / RTX4090 48 GiB；Qwen3.5-0.8B / HF / BF16。I62为62条身份训练问法；ID20为同任务留出20题（非训练集、非盲测）。M60数学60题和S4数独32题不属于I62。表中**M60为最终标记正确，S4为最终正确网格**；括号为相对本组base净变化。

| 算法 / 方式 / 配置 | 训练数据 / 预算 | 训练集上的有效性 | 同任务留出ID20 | 非训练数据能力保持：M60 / S4 | GPU专用 / 共享；RAM（GiB） | 训练秒 / 监控墙钟秒 | 结论与缺口 |
|---|---|---|---:|---|---|---|---|
| 未训练base | 无更新 | 不适用 | 0/20 | 22/60 / 9/32 | 未作本表训练测量 | — | 两个rank分组base分数相同，均各自实测 |
| SFT / MeZO exact / 完整logits | I62；r4 α8 AB；batch21 dirs2；3000步 | 全I62 answer CE 3.5801→0.0298 nats/token；已见题8题抽检8/8命中且正常stop；全62题生成率**未测** | 20/20 | 27/60（+5） / 15/32（+6） | 6.21 / .084；2.077 | 1217.1 / 1234.4 | 训练与资源同次；数学+8/-3、S4+10/-4，净增不等于零遗忘 |
| SFT / MeZO exact / head32 | 同上，仅输出头分块 | CE同上；8题抽检8/8；375个最终adapter数组与完整logits逐位相同 | 20/20 | 27/60（+5） / 15/32（+6） | **3.37 / .084；2.077** | 1333.1 / 1349.8 | 同效果省显存45.8%；未证明更快 |
| SFT / MeZO linearized / head32 | 同I62/rank/batch/seed/步数；省略交叉项 | 全I62 CE 3.5801→0.0366；已见题8题抽检8/8命中且正常stop；全62题生成率**未测** | 20/20 | 22/60（0） / 15/32（+6） | 3.37 / .084；2.080 | 1289.2 / 1305.5 | 数学+5/-5、S4+8/-2；不是InferZO等价实现 |
| SFT / 反传 / r4 α8 / off全token | I62；124步=2遍；lr5e-5 | 最后单样本loss .0002；8题抽检8/8命中且正常stop；**非全I62生成率/平均CE** | 20/20 | 24/60（+2） / 6/32（−3） | **2.57 / .084；2.301** | **19.15 / 33.1** | 数学+6/-4；S4+5/-8；身份有效但保持未通过 |
| SFT类 / BaseRSI / r16 FP32 ridge null32 | I62问题＋teacher entry；2轮 γ1.5；16训练数独＋16聊天零目标 | 回归拟合不等于token CE；已见8题忽略大小写命中8/8、大小写敏感7/8；首题有其他拼写错误；全I62生成率**未测** | 17/20 | 25/60（+3） / 2/32（−7） | 3.41 / .084；2.268 | 456.8 / 470.4 | 数学+7/-4；S4+1/-8；S4题面不重叠，但数独任务已用于null约束，非全新域 |

训练集拟合来源：[exact训练日志](evidence/2026-12-11/mezo_exact_head32/stdout.log)、[近似训练日志](evidence/2026-12-11/mezo_linearized_head32/stdout.log)、[反传日志](evidence/2026-12-11/backprop_r4_alltoken/stdout.log)。CE下降仅证明teacher-forced拟合，不能补写成训练集生成正确率。配对生成、逐题增失和资源来源为[完整汇总](evidence/2026-12-11/summary.json)、[rank4](evidence/2026-12-11/paired_r4.json)、[BaseRSI](evidence/2026-12-11/paired_basersi.json)、[null数据隔离审计](evidence/2026-12-11/data/null32.audit.json)。

### 第一批微测补全（2026-12-11，固定40步与8题）

本批只补空项，全部算法/方式行及原文保留。来源与复核见[微测证据](evidence/2026-12-11-micro/README.md)、[汇总](evidence/2026-12-11-micro/summary.json)。

| 补测缺口 | 固定测量范围 | 实测结果 | 可以填入什么 / 仍不能认定什么 |
|---|---|---|---|
| DPO × MeZO显存/RAM | 原2对数据、seed0、40步；独立资源复测 | GPU专用/共享 **5.943/.0843 GiB**；RAM **2.862 GiB**；训练 **35.1秒**、进程 **81.8秒**；52条资源采样 | 最终checkpoint SHA与原评分产物相同；填本次资源值，不覆盖原31.8秒或声称重新做了能力保持评测 |
| MeZO exact / 近似 / 反传r4训练题生成 | I62第1、9、17、25、33、41、49、57行；单条贪心、think-off/128 token；已有checkpoint | 三者均 **8/8目标命中、8/8正常stop且非退化**；base **0/8** | 补8题已见prompt抽检，**不写成全62题准确率、留出泛化或首次达到8/8的用时** |
| BaseRSI r16 clean训练题生成 | 同8题与预算；已有checkpoint | 目标忽略大小写 **8/8**；大小写敏感 **7/8**；均stop；首题另两处拼错开发者名 | 只证明目标提及抽检；不保证全文事实一致，也不推翻ID20仅17/20与S4最终2/32 |

已见题目标命中与原判分器一致，折叠空白、忽略大小写；不要求逐字重现训练answer。BaseRSI见过同prompt但使用teacher生成答案，不能描述成对I62原answer逐字拟合。独立CPU复核48条生成记录、52条资源采样、抽样行号/输入哈希及DPO历史checkpoint哈希通过。

| 后续可逐步补测的缺口 | 当前状态 | 补齐前的表格处理 |
|---|---|---|
| 全I62自由生成与事实一致性 | 本批仅8题抽检 | 保留全量未测，不把提及目标视为完整正确 |
| GRPO/GSPO/LUSPO × 反传资源与生成效果 | 两批真实短任务微测及稀疏SFT时间曲线完成 | 原行和失败成绩保留；长推理/多seed推广仍需后续测 |
| 连续时间首次达标与更密曲线 | 第二批稀疏已存checkpoint完成；BP DPO/RL final-only，MeZO/BP只观测离散点 | 表中只说“最早已测达标点”；未保存的中间时刻和first-hitting time未知 |
| DPO训练编码与严格同历史比较 | 两批文本内容均核 chosen/SFT补一个EOS、rejected去EOS；采样温度与old-policy历史、运行时张量仍非完全对照 | 保留各自实际协议和限制；不能将EOS修正等同所有训练条件完全匹配 |

### 接近训练效果时，用时到底怎样比较

**先定义“接近”：这里只能对已测指标对齐。相同ID20不等于完整训练效果相同；既没有训练集生成率，也没有所有保持指标一致时，不给“整体同效果加速比”。运行终点也不是首次达到目标的时间。**

| 比较对象 | 已达到的共同效果 | 训练时间（秒） | 资源与非训练能力差异 | 能据此判断的效率 / 不能据此判断的效率 |
|---|---|---:|---|---|
| MeZO exact 完整logits vs head32 | **最终权重逐位相同**，ID20/M60/S4均相同 | 1217.1 vs 1333.1 | GPU6.21→3.37 GiB，RAM相同 | 同效果显存下降45.8%；本次时间增加约9.5%，但full有短暂GPU测试重叠，非精确速度基准 |
| MeZO exact head32 vs 反传r4 | 同I62/off/全token，ID20均20/20 | 1333.1 vs 19.15 | 数学27 vs24；S4 15 vs6；GPU3.37 vs2.57 GiB | **仅按已达身份20/20**，终点训练用时比约69.6:1（MeZO:反传）；整体能力不同，不称同质量加速69.6倍 |
| MeZO近似head32 vs 反传r4 | ID20均20/20 | 1289.2 vs 19.15 | 数学22 vs24；S4 15 vs6 | 身份相同终点用时约67.3倍差；保持不同，不称整体等效 |
| MeZO exact vs 近似，均head32 | ID20 20/20且S4最终均15/32 | 1333.1 vs 1289.2 | 数学27 vs22；S4 solid受通用复读规则影响 | 不能为了约3.3%单次时间差忽略数学差异；无整体等效优势 |
| 本轮BaseRSI r16 vs MeZO/反传 | BaseRSI只达到ID20 17/20，未达到20/20 | 456.8 vs 1333.1 / 19.15 | S4仅2/32，明显退化 | 未达到接近的整体效果，不能因步骤少或训练短称高效 |
| 历史反传r16 / BaseRSI r64 / 旧MeZO step2800 | ID20均20/20 | 18.85 / 367.8 / 912.1 | 通道、token选择、rank、数学judge不同；保持与资源另见原表 | 只保留已达身份分数下的成本，不做整体等质量排名 |
| DPO反传 vs MeZO | 两对偏好，但M10分别5/10与3/10 | 10.651 vs 31.8 | S4旧hit1 vs13；EOS编码不同 | 数据量相同不等于效果相同；无同效果速度结论 |
| 历史GRPO vs LUSPO（MeZO） | 同训练S9轨迹预算，A12 solid均10/12 | 246.8 vs 247.8 | S4旧hit31 vs30；S9留出8 vs9 | 已测时间接近、能力有取舍；不能据单列A12称完全等效 |
| 未测/未实现组合 | 未有共同目标终点 | 未测 | 未测 | 保留组合行，不能用单元测试或每步时间代替到达目标的用时 |

以上均未重复统计，无first-to-target曲线的行只报已评终点成本。训练秒不含加载、采样、造数据、评测；监控墙钟包含进程生命周期。另一次数学偏好采样941.68秒；本轮六臂生成评测共约5.88小时，不能把10.651秒、19.15秒或456.8秒当作整条流程用时。原版的短序列、128K长上下文、算法/数据形状、失败案例和成本表在[原版完整保留区](#原版完整保留区)逐项恢复；下方此前所有新增结果也保留。

**当前算法筛选统一采用一个小模型：Qwen3.5-0.8B / HF / BF16。**这阶段要回答的是“哪种训练路径能学会指定任务、会损伤什么、实际耗多少资源”，先固定模型可减少混杂变量。所有已有holdout都是开发评测，不是盲测；没有默认赢家。

## 本轮低显存验证（2026-12-10—11）

本轮先比较**相同训练预算下的显存优化**，再比较**真实AB扰动与历史一阶近似**。InferZO官方是权重空间`ΔW=±εUVᵀ`的低秩执行，并没有省略已有LoRA同时扰动A/B时的`ΔBΔA`；该一阶近似已保留为显式实验选项。源码依据、运行配置、数据隔离和限制见[本轮证据](evidence/2026-12-11/README.md)。

训练与评测使用Qwen3.5-0.8B/HF/BF16；MeZO三组均为I62、r4/α8、逻辑batch21、AB、dirs2、seed0、3000步、step cap .025。输出头分块只减少中间logits存储，仍对完整词表归一化；不缩减逻辑batch或训练token。反传是同任务能力参考，不把不同更新预算当作等算力比较。

| 配置 | 训练方式 | 身份ID20 | 数学M60严格正确（较base变化） | 数独S4最终网格（较base变化） | 判断 |
|---|---|---:|---:|---:|---|
| 本轮未训练base（rank4组） | — | 0/20 | 22/60 | 9/32 | 同协议参考；单次贪心生成 |
| MeZO真实AB扰动 | 完整logits / 输出头分块32 | 20/20 | **27/60（+5）** | **15/32（+6）** | 两种评分路径最终adapter完全相同；分块降低显存 |
| MeZO历史一阶近似 | 输出头分块32 | 20/20 | 22/60（0） | **15/32（+6）** | 本seed数学弱于真实扰动；保留显式实验选项 |
| BaseRSI r16/FP32/null32 | ridge、γ1.5、2轮 | 17/20 | 25/60（+3） | 2/32（−7） | 未通过能力保持；rank16独立配对base同为22/60、9/32 |
| 反传r4/α8 | 全答案CE、124步 | 20/20 | 24/60（+2） | 6/32（−3） | 低成本能力参考；该配置没有保持S4能力 |

本表数学要求最终答案标记；S4要求最后显式`Answer`行是正确合法网格。ID20为目标串命中，三类指标不合成总分。逐题增失与旧judge命中见[rank4配对结果](evidence/2026-12-11/paired_r4.json)、[BaseRSI配对结果](evidence/2026-12-11/paired_basersi.json)及[汇总](evidence/2026-12-11/summary.json)。数学额外排除截断/复读的solid依次为base22、exact27、近似21、反传24、BaseRSI24；S4对应solid为7、11、13、6、2，作为输出质量诊断单独保留。


| 配置 | 训练秒 | 监控墙钟秒 | 专用/共享GPU峰值（GiB） | RAM工作集峰值（GiB） | 成本边界 |
|---|---:|---:|---:|---:|---|
| MeZO完整logits | 1217.1 | 1234.4 | 6.21 / 0.084 | 2.077 | 同次checkpoint；短暂其他GPU测试影响计时 |
| MeZO输出头分块32 | 1333.1 | 1349.8 | 3.37 / 0.084 | 2.077 | 同次checkpoint；单次运行 |
| MeZO一阶近似/分块32 | 1289.2 | 1305.5 | 3.37 / 0.084 | 2.080 | 同次训练监控；单seed |
| BaseRSI r16/FP32/null32 | 456.8 | 470.4 | 3.41 / 0.084 | 2.268 | 含teacher采集与回归；无dev扫描 |
| 反传r4/α8 | 19.15 | 33.1 | 2.57 / 0.084 | 2.301 | 同I62/off/全token参考；124步 |

目前分块32与完整logits最终adapter逐项相同，本轮专用显存6.21→3.37 GiB（约46%下降）；exact的M60严格27/60优于近似22/60，S4最终正确网格均15/32。`solid`额外使用通用重复检测，可能排除重复展示网格或重复确认的正常stop输出；因此S4 solid差异只能作为输出质量诊断，不能单独证明解题能力优劣。反传同协议S4最终网格6/32低于base9/32，说明实现正确性通过并不等于该训练配置能保持能力。BaseRSI最终网格2/32同样低于配对base9/32，清洁域外约束没有使该候选通过能力保持。WDDM进程归属峰值、CUDA allocated探针和物理驻留显存是不同口径；不要混合计算节省比例。完整logits运行中另一进程曾短暂跑GPU测试，时间对照不作为严格加速比。

## 本轮取舍与成本限制

- **保留输出头分块32作为显式低显存选项**：相同3000步、逻辑batch21、seed0下，完整/head32的最终375个adapter数组逐位相同，专用GPU峰值6.207→3.365 GiB（下降45.8%）。当前短序列配置中反传峰值仅2.572 GiB，不能笼统声称MeZO一定比反传省显存。
- **真实AB扰动作为参数扰动契约的默认；近似保留用于复现实验**。InferZO没有提供省略交叉项的依据；本seed exact在数学更好，S4最终正确网格相同。仍有逐题能力损失，且没有多seed/盲测证据，不称完全无害。
- **评分回传减少同步次数，但没有可靠加速结论**：[GPU微基准](evidence/2026-12-11/score_copy_benchmark.json)预热4次、交替20轮，旧每块回传/新每行回传中位103.972/103.124毫秒（约0.8%差异，采样范围重叠），logp最大差0，CUDA allocated峰值均1.708 GiB。保留每行回传实现，但不宣称端到端训练加速；探针仅单模型/形状/seed，未追加训练EOS，只比较最终一次输出数组。
- **不推荐本轮BaseRSI候选或反传配置作为能力保持方案**：分别损失S4最终网格7题和3题；BaseRSI同时改变rank、求解精度和null约束，只能评价组合，不能归因到单个参数。

完整生成评测还需额外成本：rank4 base/exact/近似/反传分别3691.4/3556.8/3594.1/2565.5秒，BaseRSI组base/训练后分别3880.8/3882.9秒，六臂合计约5.88小时。训练时间不含这些评测，不能将19.15秒或456.8秒当作端到端研究成本。完整logits训练的短暂GPU测试重叠也使其耗时不适合精确加速比；两条训练资源是各自同次checkpoint记录。

## 既有结果（保持历史配置与评分口径）

以下AB按行MeZO为历史一阶近似结果，不与本轮真实扰动混合排名。已有训练及资源独立复测仍各自注明边界。

### 既有算法筛选：Qwen3.5-0.8B / HF / BF16

| 算法 / 路径 | 更新方式 | 参数设置 | 训练数据 | ID20 | 数学（M60 / M10） | S4 数独 hit | 训练时间 | GPU 显存峰值¹ | RAM 峰值¹ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 基线 B1（未训练） | — | — | — | 0/20 | 旧 judge 25/60；strict-clean 22/60；M10 5/10 | 21/32 | — | — | — |
| SFT | MeZO | LoRA r4 / α8 / AB | I62 | 20/20 | strict-clean 29/60（solid 28） | 18/32 | 912.1 秒² | 6.21 / 0.08 GiB | 2.08 GiB |
| SFT | 反向传播 | LoRA r16 / α32 | I62 | 20/20 | 旧 judge 28/60（solid 26） | 16/32 | 18.85 秒² | 3.70 / 0.08 GiB | 2.29 GiB |
| SFT 类：BaseRSI 式内化 | 专用 LoRA 回归；非 token CE | 定向 LoRA r64 / α64 / down_proj | I62 问题＋固定身份 entry | 20/20 | 旧 judge 20/60（solid 18） | 1/32 | 367.8 秒² | 4.08 / 0.08 GiB | 2.27 GiB |
| DPO³ | MeZO（当前路径诊断） | LoRA r4 / α8 / AB | MATH-v3 同2对偏好 | — | M10 raw / clean / solid 均3/10（base 5/10） | 13/32（base 21/32） | 31.8 秒 | 未测 | 未测 |
| DPO | 反向传播（chosen NLL=1） | LoRA r4 / α8 | MATH-v3 完整偏好 2 对 | — | M10 raw / clean 均 5/10 | S4 1/32 | 10.651 秒² | 20.84 / 0.08 GiB | 2.24 GiB |

### 历史 RL 配置：Swift-Qwen3.8-Flash-Next GSQ-RCO / IQ3_XXS / Strata

| 算法 | 配对基线 | 更新方式 / 参数 | 训练数据 | A12 数学 | S4 / S9 数独 | 训练时间 | GPU 显存峰值¹ | RAM 峰值¹ |
|---|---|---|---|---:|---:|---:|---:|---:|
| 基线 B2（GRPO） | — | — | — | hit 11/12；solid 10/12 | 29/32；11/12 | — | — | — |
| GRPO | B2 | MeZO；LoRA r4 / α8 / B-only | S9 轨迹（1 题、4 条） | hit 10/12；solid 10/12 | 31/32；8/12 | 246.8 秒² | 41.26 / 7.82 GiB | 9.32 GiB |
| 基线 B3（GSPO） | — | — | — | hit / solid 11/12 | 30/32；11/12 | — | — | — |
| GSPO | B3 | MeZO 序列数分母修复；LoRA r4 / α8 / B-only | 同 S9 轨迹 | hit 11/12；solid 9/12 | 32/32；7/12 | 239.9 秒² | 41.48 / 7.95 GiB | 10.21 GiB |
| LUSPO | B2 | MeZO；LoRA r4 / α8 / B-only | 同 S9 轨迹 | hit 12/12；solid 10/12 | 30/32；9/12 | 247.8 秒² | 41.29 / 7.79 GiB | 9.27 GiB |

### 运行预算与计时边界

以下是本机已有记录，不是推荐默认值；环境为 Windows、RTX 4090 48 GiB、Python 3.13.12。原训练运行与资源复测分开列，完整配置见[运行元数据](evidence/2026-12-10/training_runs.json)与[资源复测命令](evidence/2026-12-10/resource_runs/manifests/)。

| 实验 | 评分 checkpoint / 预算 | 原评分运行记录 | 资源复测训练时间（秒） | 资源复测进程监控墙钟（秒） / 样本数 |
|---|---|---|---:|---:|
| SFT / 按行 MeZO | step2800；完整运行3000步；batch21、AB、momentum .9、位移上限 .025、seed0 | 912.1秒为2800次更新累计步时；完整3000步981.8秒 | 1149.5（3000步） | 1167.1 / 782 |
| SFT / backward | 124步；I62两遍；lr 5e-5；seed0 | 训练18.85秒；run_secs 26.792秒 | 18.701 | 36.4 / 24 |
| BaseRSI / 固定 entry | 两轮；γ1.5；ridge；无null/dev | 训练367.8秒；wall 402.8秒；timing_version=2 | 416.8（timing_version=2） | 464.0 / 311 |
| DPO / MeZO³ | 40步；同2对数据；AB、dirs2、无步长上限；cosine 2e-5→1e-6；seed0 | 训练31.8秒；配对评测约4352秒 | 未测 | 未测 |
| DPO / backward | 40步；2对×20轮；β .1、chosen NLL=1；cosine 2e-5→1e-6；seed0 | 训练10.651秒；run_secs 19.265秒 | 20.710 | 34.6 / 23 |
| GRPO / MeZO | 8步；单题4轨迹回放；B-only；cosine 5e-5→1e-5；位移上限 .02；seed0 | 训练246.8秒 | 231.4 | 296.4 / 202 |
| GSPO / MeZO | 同RL预算；序列数分母修复版本 | 训练239.9秒 | 231.5 | 297.6 / 191 |
| LUSPO / MeZO | 同RL预算 | 训练247.8秒 | 231.5 | 298.7 / 204 |

RL 训练时间不含轨迹采样和独立评测；数学偏好数据采样记录为941.68秒，不能把10.651秒解释为端到端实验成本。不同运行的用时差异没有经过重复统计，不作为加速比证据。S9 所有方法共用同一份11/12基线；B2/B3只区分S4/A12的配对评测会话。

**实现状态（不代表评测结果）**

| 训练目标 | MeZO | 反向传播 | BaseRSI 式内化 |
|---|---|---|---|
| SFT | 已测 | 已测 | 独立激活内化算法已测（非token CE替换器） |
| DPO | 已测（诊断配置，见³）；新算术微测已完成 | 已测；新微测已完成 | 原目标不直接适用回归器；管线需另设计 |
| GRPO | 历史已测；新微测已完成 | 已实现且真实微测完成；完整通用能力仍待更广验证 | 非GRPO目标等价；奖励引导teacher管线另计 |
| GSPO | 历史已测；新微测已完成 | **本轮已接入并真实微测完成** | 非GSPO目标等价；不标成通用optimizer漏实现 |
| LUSPO | 历史已测；新objective归一化微测完成 | 已实现且真实微测完成 | 非LUSPO目标等价；不复用别的方法成绩 |

说明：主结果表只列已有训练和评测结果；“实现状态”表用来区分未测与未实现。`—`表示不适用。B1/B2/B3 是未训练参考模型；RL 的 B2 与 B3 按各自算法配对，不能混作同一基线。表格按研究阶段分开：0.8B 是当前算法筛选；RL 是不同模型、推理后端与题集的历史流程实验，不能与 0.8B 横向排算法优劣。

¹ GPU 峰值依次为专用 / 共享显存；RAM 是训练 PID 和其子进程的工作集峰值。监控循环每次查询后等待 1 秒，**实际间隔还包含计数器查询开销**，可能漏掉更短尖峰；各运行采样条数见资源明细。专用 / 共享是 WDDM 进程计数器归属，不等于物理驻留显存；共享 GPU 内存可能与 RAM 工作集重叠，不能直接相加。RAM 工作集也不含所有系统文件缓存，不能当作整机总内存需求。

² 分数和训练时间保留原评分 checkpoint 的数据；资源值来自同一代表配置的独立复测，不是原运行的追溯读数。MeZO SFT 资源复测为 3000 步，原评分 checkpoint 为 2800 步；资源采集覆盖进程生命周期（含加载和自检），训练时间则按原评分运行记录。

³ 本次DPO-MeZO使用当前实现完成训练及配对评测，详见[评测](evidence/2026-12-10/dpo_mezo.json)和[运行配置](evidence/2026-12-10/dpo_mezo_run.json)。M10为5→3/10（+0/-2），S4为21→13/32（+3/-11）。40步中6步触发rel>0.05，最大0.3215；未进行学习率搜索，GPU/RAM峰值未采样。[编码审计](evidence/2026-12-10/dpo_mezo_eos_audit.json)确认两条rejected末尾EOS均保留，与反传剥离策略不同，因此不是编码完全对齐的方法比较，不能据此淘汰DPO或MeZO。

**数据与评分口径**

- I62 是身份 SFT 训练问法；ID20 是 20 题身份留出评测，但已反复用于开发和选 checkpoint，不是盲测。`M60` 是 60 题数学集，使用 think-off / 1024 token 预算；`S4` 是 4×4 数独 32 题，think-off / 2048 token 预算。二者是能力保持读数，不与身份命中率合并成总分。`A12` 是 AIME 12 题，think-off / 16384 token 预算；`S9` 是独立的 9×9 数独 12 题留出集。各题集难度、模型和判分方式不同，分数只在同一题集与配对基线内解释。
- Math 的 `hit / raw` 是原判分器的命中数；`strict-clean` 要求最终答案标记；`solid` 进一步排除未正常结束或复读环。SFT 旧 judge 数字与 MeZO strict-clean 数字不是同一判分口径。DPO 的 M10 是专门的 10 题偏好试验小集。
- Sudoku 列是历史判分器的 gold 数字串命中数（judge hit），**不是最终网格严格合法正确率**。旧逐题记录未保留实际命中位置，且 `ok` 与首个候选网格的 `legal` 可能不同；证据包已从源题集补回 gold 并保留已有生成片段，但仍不能独立重判全部生成。S9 只有一个训练题组，不能当作广泛的数独能力证据。RL 的 A12 同时展示 `hit` 与排除复读、不正常结束后的 `solid`。
- 当前评测主要是生成模式和开发集读数，不是盲测。可提交的逐题判定、训练元数据和资源采样已整理到[实验审阅证据](evidence/2026-12-10/README.md)。该目录保留来源 SHA-256；历史结果是本次从已有文件核对导出，不冒称本次重跑。

## 怎样读这张表

- 每个结果表的标题限定模型和实验阶段；参数设置、训练集、评测及资源按行列出。主表只列已完成训练结果；实现矩阵列出算法与更新方法的可用状态。
- 训练只接触同一行的训练数据。ID20、M60、S4、A12 和 S9 均作评测，不把训练样本上的拟合分数当作泛化结果。身份训练要同时检查身份学习与数学、数独的变化。
- 统一的当前筛选模型是 Qwen3.5-0.8B。Math60 有 Level 1–5 各 12 题；strict-clean 口径下 base 22/60、MeZO 29/60（solid 28/60）。Level 4–5 的 base 有 19/24 题截断，MeZO 总计截断 28/60。S4 base 为 21/32；这些小模型开发题集不能直接当作 35B/125B 能力标尺。
- RL 的历史模型不是“引擎默认”，而是 Swift-Qwen3.8-Flash-Next GSQ-RCO IQ3_XXS Strata pack。单个 GGUF shard 的 83.66B 张量计数不是完整模型参数量，不能用来否定或确认历史 125B 标签；应以完整 variant 和量化文件为准。历史 S9 只有一个训练题组，RL 结果不参与当前 0.8B 算法排名。
- **35B 后续模型：Qwen4-35B-A3B UD-Q4_K_XL，4-bit。**官方 Strata main（2026-12-08，`3c18849d1`）已包含此内置安装项；GGUF 来自 [Unsloth Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)，固定 revision `85a51187d937d87d799be9a10fa30732ee31432c`；shard1 24.72 GB、共享 PLE shard 11.52 GB。按要求选 Q4，不选更高精度。官方 Setup 在 RTX 4090 48GB / 64GB RAM 的只读 `--check` 通过；`--no-start` 安装停在签名 engine feed 的 TLS EOF，没有下载模型或 engine，因此 Qwen4 仍未安装、未评测。旧 Qwen3.6 文件已清理；旧引擎对 IQ3 的报错不是 Qwen4 支持证据。


## 为什么现在统一0.8B，怎样比较模型规模

**现在先统一0.8B做算法筛选。**这三个现有题集能在0.8B上观察身份学习、数学变化和数独保持；它们不能未经base难度校准就直接量化三种模型的能力进化：强模型可能在数学/数独上遇到天花板，或因答案格式和输出长度遇到不同判分问题。

后续跨模型能力测量使用共同benchmark核心、固定prompt/判分/预算，先报每个模型的未训练绝对分；再给每种模型跑同任务难度梯度，另选base不在地板/天花板的模型内训练增益/保持集。共同集上的绝对分用来比较模型起点；训练效果按每个模型的`trained − paired base`计算。身份任务对三种基座训练同一显式事实；数学和数独用难度梯度校准，不强迫现有Math60/S4一定对更大模型有测量分辨率。

当前算法试验统一Qwen3.5-0.8B。规模扩展候选为 **Qwen4-35B-A3B UD-Q4_K_XL / 4-bit** 和历史模型变体 **Swift-Qwen3.8-Flash-Next GSQ-RCO IQ3_XXS / Strata**；二者不是当前同一benchmark的配对结果。最新官方源码于2026-12-08提交`3c18849d1`已包含Qwen4-35B目录/安装器；但当前训练checkout `feat/train_support`位于2026-12-05且比该官方main落后2787 commits，本机没有`strata`安装命令或Qwen4权重，官方HTTPS feed在本次会话不可达。所以上表尚未把Qwen4写成已测结果，也不会回退/覆盖此含未提交训练改动的工作树。恢复官方安装源后由新版Strata内置安装器选择Qwen4-35B-A3B的UD-Q4_K_XL（Unsloth官方4-bit文件），再按同一协议校准base后纳入跨规模测试。

## 自动化验证

本轮在 Windows / Python 3.13.12 上运行，设置 `PYTHONUTF8=1`：

最新修复与低显存实现验证：显式设置`CUDA_VISIBLE_DEVICES=''`、`PYTHONUTF8=1`运行完整训练套件，**1011 passed、7 subtests passed、18 warnings**，记录见[测试日志](evidence/2026-12-11/tests_cpu.txt)。评分回传优化后相关子集**27 passed**，严格答案诊断另有**2 passed**。以下保留上一轮记录：

- `python -m pytest training/tests -q`：**976 passed**，另有 7 个子测试通过；17 条警告，不影响退出状态。警告主要来自 PyTorch JIT 弃用、Windows stub server 关闭 socket 时的 `WinError 10038`，以及 SWIG 类型弃用。
- 将 `PYTHONPATH` 设为 `terminal` 后运行 `python -m unittest -q serve.test_training_api`：**7 passed**。API 测试文件位于 `terminal/serve/`，从仓库根目录运行需把 `terminal` 加入模块搜索路径。
- 本次以 `python training/evidence/2026-12-10/verify_evidence.py` 校验审核材料：**12 份评测文件、1188 条逐题记录、checkpoint 计时、README 本地链接及 54 个快照文件哈希通过**。这验证的是导出数据内部一致性，不是重新判分或训练复现。

这些是上一轮自动化测试，不会生成训练分数。2026-12-10 的DPO-MeZO训练与M10/S4配对评测已完成并列入主表；资源峰值未测。当时反传GRPO/LUSPO仍无该历史表测量；本轮已补反传GRPO/GSPO/LUSPO真实微测与GSPO入口，见前面的十臂表。单元测试通过仍不能替代效果评测。证据包可从仓库根目录运行 `python training/evidence/2026-12-10/verify_evidence.py` 核对计数、计时、资源采样峰值、链接和快照哈希。

## 低资源优化优先级

反向传播的定位是**实现正确性参考**：检查损失、梯度、LoRA挂点、EOS和评测契约是否正确；不把它作为大模型优先训练路线，因为其显存和内存开销不适合当前目标。

后续优化按以下顺序进行：

1. **MeZO / 按行方向**：先固定训练步数、数据、seed和位移上限，分别调 `batch-rows`、LoRA因子、方向数和停止点；每组都要同时报告身份命中、数学/数独保持、训练时间、GPU专用/共享显存和RAM。
2. **BaseRSI**：优先检查域外零目标约束、rank、gamma和null/context权重的副作用；不能只看拟合时间，必须以ID20和保持集配对结果决定是否保留。
3. **DPO/GRPO/LUSPO**：只有在数据有足够偏好差异或组内奖励方差时才继续；小样本、EOS不一致或奖励契约不完整的结果只作诊断，不作默认方案。

当前没有被证明同时满足“有效、无害、低消耗、高效”的方案。低资源实验必须使用同一配对基线和同一评分口径；降低显存或训练时间本身不算优化成功。


## 低资源候选实测

详细记录见[低资源 MeZO 证据](evidence/2026-12-10/low_resource_mezo.md)。本轮固定 I62、rank4、alpha8、AB、dirs2、seed0、3000步和绝对 step cap .025，只改变批处理方式：

| 配置 | 逻辑 batch | 物理 score batch | ID20 | Math60 raw / clean / solid | S4 judge hit | 训练时间 | 专用 GPU | RAM | 判断 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 原按行 MeZO | 21 | 21 | 20/20 | 32/60 / 29/60 / 28/60 | 18/32 | 约912.1秒 | 6.21 GiB | 2.08 GiB | 低资源基线 |
| 逻辑 batch 减为7 | 7 | 7 | 0/20 | 29/60 / 24/60 / 24/60 | 4/32 | 1138.9秒 | 3.15 GiB | 2.08 GiB | 淘汰：身份未学会，数独严重退化 |
| 逻辑 batch21、物理微批7 | 21 | 7 | 20/20 | 27/60 / 26/60 / 26/60 | 19/32 | 2055.0秒 | 3.37 GiB | 2.08 GiB | 显存受限诊断开关，不是默认方案 |

反向传播只作为实现正确性参考：验证损失、梯度、LoRA挂点、EOS和评测契约，不作为当前大模型优先训练路线。物理微批保住了该次身份学习；相对**3000步资源复测**的1149.5秒，2055.0秒约为1.79倍，专用GPU峰值6.21→3.37 GiB（约46%下降）。912.1秒属于独立原运行step2800 checkpoint，不能与微批3000步计算严格加速比。历史AB训练均省略了交叉项，本轮另作真实扰动与近似的匹配比较。

- EOS修复后DPO仍只有2对偏好：Math10没有数学净增，Sudoku4降至1/32；不能据此否定DPO整体。
- 数学RL候选32条中29条截断、3条完整错答，无完整混合奖励组，故没有数学GRPO/LUSPO训练结果。S9唯一错轨迹为72位、不符合81位契约。
- 所有训练结果仍是单seed开发数据。现无配置被证明同时有效、近乎无害、高效且低资源；有限搜索不能证明“几乎无法改进”。

核心证据、原始资源采样及脱敏运行日志见[实验审阅证据](evidence/2026-12-10/README.md)。评分文件的来源与 SHA-256 见[来源索引](evidence/2026-12-10/sources.json)。权重和未脱敏生成全文仍保存在本地，不随此摘要提交；因此证据可复核计数和配置，但尚不能离线重判全部生成答案。尚未提交PR或取得维护者审核。


## 原版保留说明

原版历史说明、全部表格、算法入口、预算、失败案例、长上下文资源记录和操作说明已逐字保留于本文件开头。本补充区保留全部新增批次。历史模型标签、默认值、旧判分和定性结论仅适用于对应实验；不把历史宽泛性能结论扩展到未测模型与任务。

<!-- appended-training-results:end -->
