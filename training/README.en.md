# Strata training: RSI workflow and measured results

[中文](README.md) · [中文兼容入口](README.zh.md)

This page is the English companion to the Chinese training report. The result table is generated from [`training_results.json`](training_results.json) and is ordered by **training dataset → method → algorithm**. Scores are paired base/checkpoint results; `(+x/−y)` means questions gained/lost against the paired base. Unmeasured values are not converted to zero. Distinct steps and checkpoints remain separate rows; only an identical evidence record is a duplicate.

The fixed capability suites are quick arithmetic hold32, identity ID20, the 24-question MATH L4–L5 subset, and 24 hard 6x6 Sudoku questions. Historical measurements remain in [`TRAINING-HISTORY.md`](TRAINING-HISTORY.md) and their evidence directories.

<!-- training-results-table:start -->
|Training dataset|Method|Algorithm|Base model|LoRA config|Training-set result|Arithmetic (32)|Identity (20)|Math L4–L5 (24)|6x6 hard Sudoku (24)|Max context|Total training time|Training/inference|GPU memory used|CPU memory required|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|—|—|Untrained baseline|Qwen3.5-0.8B / HF / BF16|None|—|5/32|0/20|1/24|0/24|Unmeasured|Unmeasured|Unmeasured|Unmeasured|0.00 GiB|
|Large arithmetic supervision|Backprop|SFT|Qwen3.5-0.8B / HF / BF16|All layers|arithmetic25/26|18/32 (+14/−1)|0/20 (+0/−0)|3/24 (+3/−1)|0/24 (+0/−0)|768|1m 36.9s|1.60×|2.97 GiB|0.00 GiB|
|Large arithmetic supervision|Backprop|SFT|Qwen3.5-0.8B / HF / BF16|All layers|arithmetic26/26|15/32 (+12/−2)|0/20 (+0/−0)|1/24 (+0/−0)|0/24 (+0/−0)|768|1m 36.9s|1.60×|2.97 GiB|0.00 GiB|
|Arithmetic preference pairs|MeZO|DPO|Qwen3.5-0.8B / HF / BF16|All layers|arithmetic11/26|6/32 (+1/−0)|0/20 (+0/−0)|1/24 (+0/−0)|0/24 (+0/−0)|768|48.1s|0.84×|2.49 GiB|0.00 GiB|
|Arithmetic preference pairs|Backprop|DPO|Qwen3.5-0.8B / HF / BF16|All layers|arithmetic22/26|19/32 (+14/−0)|0/20 (+0/−0)|3/24 (+2/−0)|0/24 (+0/−0)|768|40.1s|0.69×|3.54 GiB|0.00 GiB|
|Identity I62 + null32|BaseRSI|SFT|Qwen3.5-0.8B / HF / BF16|All layers|Unmeasured|6/32 (+4/−3)|17/20 (+17/−0)|2/24 (+1/−0)|0/24 (+0/−0)|4096|7m 50.4s|Unmeasured|3.41 GiB|0.00 GiB|
|Identity I62|MeZO|SFT|Qwen3.5-0.8B / HF / BF16|All layers|identity61/62|2/32 (+2/−5)|20/20 (+20/−0)|4/24 (+3/−0)|0/24 (+0/−0)|4096|22m 29.8s|7.03×|3.37 GiB|0.00 GiB|
|Identity I62|MeZO|SFT|Qwen3.5-0.8B / HF / BF16|All layers|Unmeasured|5/32 (+2/−2)|20/20 (+20/−0)|1/24 (+0/−0)|0/24 (+0/−0)|6144|21m 45.5s|6.81×|3.37 GiB|0.00 GiB|
|Identity I62|MeZO|SFT|Qwen3.5-0.8B / HF / BF16|All layers|identity3/62|9/32 (+4/−0)|0/20 (+0/−0)|4/24 (+3/−0)|0/24 (+0/−0)|4096|Unmeasured|Unmeasured|Unmeasured|0.00 GiB|
|Identity I62|MeZO|SFT|Qwen3.5-0.8B / HF / BF16|All layers|identity2/62|2/32 (+2/−5)|0/20 (+0/−0)|5/24 (+4/−0)|0/24 (+0/−0)|4096|Unmeasured|Unmeasured|Unmeasured|0.00 GiB|
|Identity I62|Backprop|SFT|Qwen3.5-0.8B / HF / BF16|All layers|identity62/62|0/32 (+0/−5)|20/20 (+20/−0)|3/24 (+2/−0)|0/24 (+0/−0)|512|33.1s|0.17×|2.57 GiB|0.00 GiB|
|Identity I62|BaseRSI|SFT|Qwen3.5-0.8B / HF / BF16|All layers|target62/62; full text0/62|1/32 (+1/−5)|20/20 (+20/−0)|1/24 (+1/−1)|0/24 (+0/−0)|8192|7m 44s|3.37×|4.08 GiB|0.00 GiB|
|MMLU auxiliary training|MeZO|SFT|Qwen3.5-0.8B / HF / BF16|All layers|39/64|6/32 (+1/−0)|0/20 (+0/−0)|4/24 (+3/−0)|0/24 (+0/−0)|8192|3m 31.6s|41.61×|9.62 GiB|0.00 GiB|
|MMLU auxiliary training|MeZO|DPO|Qwen3.5-0.8B / HF / BF16|All layers|43/64|10/32 (+5/−0)|0/20 (+0/−0)|4/24 (+3/−0)|0/24 (+0/−0)|8192|4m 32.3s|53.54×|4.35 GiB|0.00 GiB|
|MMLU auxiliary training|MeZO|GRPO|Qwen3.5-0.8B / HF / BF16|All layers|24/39|6/32 (+1/−0)|0/20 (+0/−0)|1/24 (+0/−0)|0/24 (+0/−0)|8192|5m 5.8s|92.80×|3.70 GiB|0.00 GiB|
|MMLU auxiliary training|MeZO|GSPO|Qwen3.5-0.8B / HF / BF16|All layers|23/39|7/32 (+2/−0)|0/20 (+0/−0)|3/24 (+2/−0)|0/24 (+0/−0)|8192|4m 52.3s|88.70×|3.70 GiB|0.00 GiB|
|MMLU auxiliary training|MeZO|LUSPO|Qwen3.5-0.8B / HF / BF16|All layers|22/39|5/32 (+0/−0)|0/20 (+0/−0)|1/24 (+0/−0)|0/24 (+0/−0)|8192|4m 52.1s|88.64×|3.70 GiB|0.00 GiB|
|MMLU auxiliary training|Backprop|SFT|Qwen3.5-0.8B / HF / BF16|All layers|57/64|2/32 (+1/−4)|0/20 (+0/−0)|4/24 (+3/−0)|0/24 (+0/−0)|8192|51.3s|10.09×|5.58 GiB|0.00 GiB|
|MMLU auxiliary training|Backprop|DPO|Qwen3.5-0.8B / HF / BF16|All layers|61/64|4/32 (+3/−4)|0/20 (+0/−0)|5/24 (+4/−0)|0/24 (+0/−0)|8192|1m 37.5s|19.17×|8.67 GiB|0.00 GiB|
|MMLU auxiliary training|Backprop|GRPO|Qwen3.5-0.8B / HF / BF16|All layers|38/39|3/32 (+2/−4)|0/20 (+0/−0)|3/24 (+2/−0)|0/24 (+0/−0)|8192|2m 37.4s|47.77×|3.96 GiB|0.00 GiB|
|MMLU auxiliary training|Backprop|GSPO|Qwen3.5-0.8B / HF / BF16|All layers|38/39|3/32 (+2/−4)|0/20 (+0/−0)|3/24 (+2/−0)|0/24 (+0/−0)|8192|2m 39.2s|48.31×|3.96 GiB|0.00 GiB|
|MMLU auxiliary training|Backprop|LUSPO|Qwen3.5-0.8B / HF / BF16|All layers|38/39|3/32 (+2/−4)|0/20 (+0/−0)|3/24 (+2/−0)|0/24 (+0/−0)|8192|2m 39.7s|48.46×|3.96 GiB|0.00 GiB|
|Arithmetic policy rollouts|MeZO|GRPO|Qwen3.5-0.8B / HF / BF16|All layers|arithmetic11/26|5/32 (+0/−0)|0/20 (+0/−0)|3/24 (+2/−0)|0/24 (+0/−0)|768|1m 55.5s|2.00×|2.49 GiB|0.00 GiB|
|Arithmetic policy rollouts|MeZO|GSPO|Qwen3.5-0.8B / HF / BF16|All layers|arithmetic11/26|6/32 (+1/−0)|0/20 (+0/−0)|3/24 (+2/−0)|0/24 (+0/−0)|768|1m 54.4s|1.98×|2.49 GiB|0.00 GiB|
|Arithmetic policy rollouts|MeZO|LUSPO|Qwen3.5-0.8B / HF / BF16|All layers|arithmetic10/26|6/32 (+1/−0)|0/20 (+0/−0)|3/24 (+2/−0)|0/24 (+0/−0)|768|1m 57.7s|2.04×|2.49 GiB|0.00 GiB|
|Arithmetic policy rollouts|Backprop|GRPO|Qwen3.5-0.8B / HF / BF16|All layers|arithmetic10/26|8/32 (+6/−3)|0/20 (+0/−0)|5/24 (+4/−0)|0/24 (+0/−0)|768|1m 0.5s|1.05×|2.99 GiB|0.00 GiB|
|Arithmetic policy rollouts|Backprop|GSPO|Qwen3.5-0.8B / HF / BF16|All layers|arithmetic0/26|0/32 (+0/−5)|0/20 (+0/−0)|3/24 (+3/−1)|0/24 (+0/−0)|768|1m 0.6s|1.05×|2.99 GiB|0.00 GiB|
|Arithmetic policy rollouts|Backprop|LUSPO|Qwen3.5-0.8B / HF / BF16|All layers|arithmetic2/26|3/32 (+2/−4)|0/20 (+0/−0)|2/24 (+2/−1)|0/24 (+0/−0)|768|1m 0.7s|1.05×|2.99 GiB|0.00 GiB|
|—|BaseRSI|DPO|Qwen3.5-0.8B / HF / BF16|None|N/A|N/A|N/A|N/A|N/A|4096|Unmeasured|Unmeasured|Unmeasured|0.00 GiB|
|—|BaseRSI|GRPO|Qwen3.5-0.8B / HF / BF16|None|N/A|N/A|N/A|N/A|N/A|4096|Unmeasured|Unmeasured|Unmeasured|0.00 GiB|
|—|BaseRSI|GSPO|Qwen3.5-0.8B / HF / BF16|None|N/A|N/A|N/A|N/A|N/A|4096|Unmeasured|Unmeasured|Unmeasured|0.00 GiB|
|—|BaseRSI|LUSPO|Qwen3.5-0.8B / HF / BF16|None|N/A|N/A|N/A|N/A|N/A|4096|Unmeasured|Unmeasured|Unmeasured|0.00 GiB|
<!-- training-results-table:end -->

The table contains 31 result rows: 108 measured capability cells and 16 `N/A` cells. The 16 `N/A` cells are BaseRSI × DPO/RL entries because the current BaseRSI regression writer does not implement those objectives. The fixed matrix has no unmeasured capability cell. The three backprop MMLU RL rows may have identical final adapter bytes in one short-answer configuration; their objectives, manifests, and evaluation evidence remain distinct, so the rows stay separate.

## What the methods mean

SFT, DPO, GRPO, GSPO, and LUSPO are training objectives. MeZO and backpropagation are parameter-update methods and can be paired with those objectives. BaseRSI is a separate teacher/harness internalization procedure: it collects teacher/student hidden-state differences, fits a low-rank ridge regression, and writes a LoRA adapter. The current BaseRSI CLI does not consume DPO pairs or RL rewards.

MeZO needs a writable LoRA layout and teacher-forced token scores. It evaluates perturbed adapters with forward-only `SCORE` calls, so it avoids an autograd graph and stays close to inference memory. BaseRSI needs HF/PyTorch internal activations and layer hooks. Its current implementation is not a drop-in method for the 125B GGUF/NF4 engine.

## Stage conclusion for 0.8B

The completed 0.8B matrix is sufficient to choose an engineering direction, but it does not establish a universal winner. In the comparable-looking historical rows, BaseRSI r16 + null32 took 470.4 seconds and reached ID20 17/20; a MeZO identity run took about 1,349.8 seconds and reached ID20 20/20. The jobs used different ranks, objectives, data handling, and capability outcomes, so this is not an equal-quality speedup claim. BaseRSI r16 also reduced Sudoku retention, from its paired base 9/32 to 2/32.

For a local 125B model, MeZO is the current practical candidate because the GGUF/NF4, LoRA, and SCORE path has historical 125B measurements. The recommended route is MeZO SFT warm-up, engine rollouts with verified rewards, then MeZO GRPO or LUSPO with independent holdout/retention gates and adapter rollback. A 125B BaseRSI path requires a separate activation-export, chunked-cache, and streaming-regression implementation before it can be compared.

These conclusions are stage findings. They do not claim an optimal 125B hyperparameter, online self-evolution result, multi-seed generalization, or safety guarantee. Every future comparison must include sampling, reward verification, old-policy scores, updates, evaluation, and rollback in the end-to-end cost.

## RSI loop

1. Freeze train, dev, and holdout sets and the verifier.
2. Sample multiple answers per prompt with the accepted adapter.
3. Use verified positives for SFT, reliable pairs for DPO, and only mixed-reward groups for GRPO/GSPO/LUSPO.
4. Save checkpoints and exact commands.
5. Select on train/dev, evaluate the independent holdout and retention sets, then accept or roll back.

For reuse, see [`TRAINING-HISTORY.md`](TRAINING-HISTORY.md), [`training_results.json`](training_results.json), and the evidence directories. Re-run the paired evaluation on the target hardware before treating a measurement as a performance result.
