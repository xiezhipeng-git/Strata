# Strata 训练报告入口

当前训练结果见同目录[README.md](README.md)。当前算法筛选统一采用 **Qwen3.5-0.8B / BF16 / HF**。主表按配对base报告快速算术、身份命中、数学最终答案标记和数独最终正确网格，并在独立列记录完整训练时间、WDDM进程专用/共享GPU归属采样峰值与RAM工作集。历史不同模型、训练配置和旧judge结果另表保留，不混合排名。

目前没有同时证明有效、近乎无害、高效、省资源的默认方案。0.8B结果是开发评测，单seed，不是盲测；小模型有一定难度的训练题无需全部记住，本阶段重点看配对训练增益及其代价，并报告非目标退化，不以训练集全对作为准入门槛。后续35B/125B实验要求训练数据接近全对，并另用留出集检查泛化。MeZO/BaseRSI/DPO/RL的资源实测日志与量化说明也列在主README。

MMLU十组训练及配对train/dev/test已完成严格核验，见[中文训练阶段报告](evidence/2026-12-14-mmlu-training/review_reports/training_stage_zh_20261213T211207Z_26e4316e.md)。该报告是固定能力补测前快照：历史能力批次、MMLU固定能力40项和extra 12项仍须分别完成核验、整合预览审阅和应用，不能把训练完成写成整张矩阵完成。MMLU中的RL使用固定离线轨迹，不是在线自进化；DPO本身也不提供探索证据。

## 模型规模比较计划

当前四套固定能力题集与独立MMLU实验可用于0.8B内的算法诊断，不能直接量化0.8B、35B、125B的共同能力进化。先完成0.8B的既定实验与能力配对，再由完整数据判断大模型是否有必要补测。大模型只验证小模型无法回答的关键问题，如容量地板、MoE/量化后端和真实探索闭环，不复制整个小模型矩阵。具体模型、任务、预算与通过条件须先固定；若比较规模，先测相应base能力并校准难度，分开报告绝对能力和配对训练变化。

- 35B：使用新 **Qwen4-35B-A3B UD-Q4_K_XL（4-bit）**，不是旧Qwen3.6。官方2026-12-08 main（`3c18849d1`）提供内置安装器；GGUF源为[Unsloth Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)，该量化固定revision为`85a51187d937d87d799be9a10fa30732ee31432c`，模型shard1 24.72 GB、PLE shard 11.52 GB。新版官方Setup `--check`在RTX4090 48GB、64GB RAM判定可运行。实际`--no-start`安装在官方GitHub签名feed TLS EOF处停止，未下载模型/引擎，所以仍标未安装、未评测。旧Qwen3.6权重已清理，旧引擎IQ3拒绝结果与新Qwen4无关。当前训练checkout为2026-12-05个人`feat/train_support`，比官方main旧2787 commits；未切换/覆盖含未提交改动的工作树。
- 大模型历史实验要写具体variant：例如 **Swift-Qwen3.8-Flash-Next GSQ-RCO IQ3_XXS / Strata**。GGUF头读取83.66B tensor weights；既有社区资料称该MoE系列为125B。它不是“引擎默认”，也不和HF 0.8B分数横向排名。

详见[README.md](README.md)的固定结果矩阵、模型选择说明和资源日志链接。
