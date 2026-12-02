# 七基线的论文实现

本目录的 Python 模块取自服务器实验归档 `paper_seed012_completion_20261201/code/arc_bench/`。训练入口在项目的 `scripts/bench/baseline.py`，保留源实验的框架选择、学习率和 Arc-1DCNN 的 BatchNorm 统计量重估。数据根目录及运行环境由 `configs/bench/server.json` 提供。

`engines/seed0_local_backbones.py` 管理本地实现的预处理与训练，`engines/seed0_backbones.py` 接入当前源版本的三个基线。模型定义在 `models/baselines/` 和 `models/hzy_current_baselines/`。门控校正的训练、融合与回放在 `models/output_correction_current/`。原生 CNN–SNN 的实验入口使用项目自身的 `src/arc_model/implementations/`。
