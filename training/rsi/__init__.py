"""RSI 闭环（递归自我改进）：采样 → 验证 → 建数据 → 训练 → 统一考场 → 门控。

模块分工：
  * `build.py`  纯逻辑：建训练数据 + 轮次门控（不 import torch，可直接测）
  * `sample.py` torch 后端采样器（temperature；与考场的贪心是两套 decode 协议）
  * `loop.py`   编排：调项目自己的训练入口（mezo.py / backward/sft.py）与统一考场
"""
