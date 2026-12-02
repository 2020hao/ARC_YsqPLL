# 电弧实验运行手册

从仓库根目录执行命令。服务器配置为 `configs/bench/server.json`。训练输出写入当前项目的 `outputs/bench/`，原始录波、输入归档、旧权重均可只读挂载。

## 按职责定位代码

| 工作环节 | 首先查看的文件 | 产生或读取的内容 |
|---|---|---|
| 配置、批量调度 | `configs/bench/server.json`、`scripts/bench/experiment.py` | 数据及环境路径、模型 × 种子 × 折的任务 |
| 准备和加载 | `scripts/bench/ch6/`、`scripts/bench/prepare_baselines.py`、`scripts/bench/cohort.py` | 窗口身份、标签、输入张量、训练与测试行号 |
| 自有模型训练 | `scripts/bench/native.py`、`scripts/bench/variants.py` | 选用前端、组装消融网络、执行内外折训练 |
| 基线训练与校正 | `scripts/bench/baseline.py`、`scripts/bench/correction.py` | 骨干权重、训练折内拟合的校正头、留出预测 |
| 指标与结果 | `scripts/bench/evaluate.py`、`releases/` | 合并各外折、计算各随机种子指标、查看已收录的结果 |

## 1. 选择模型和实验

| 在命令中使用的名称 | 实现和修改位置 |
|---|---|
| full | CNN–SNN 完整模型。网络和 36 维摘要在 `src/arc_model/implementations/dynamic_state_net/` |
| fixed、sogi | 分别从固定 20 ms、SOGI 输入训练同一网络。输入选择在 `scripts/bench/native.py` |
| no_summary、single | 去掉动态摘要，或保留当前周波。实现见 `scripts/bench/variants.py` |
| avgpool、tcn、gru | 用平均池化、TCN、GRU 替换时间聚合模块。实现见同一文件 |
| sogi_rep1、sogi_rep2、sogi_rep3 | 开启 TF32 和 cuDNN benchmark 的 SOGI 重复运行。使用相同种子，单独汇总 |
| arcnet、arc1、rwham、wavelet | ArcNet、Arc-1DCNN、RWHAM、Wavelet ResNet50。网络及预处理见 `third_party/paper_baselines/arc_bench/models/baselines/` 对应子目录 |
| fenet、hydra、fusion | ArcFENet、HYDRA、ArcFusionNet。原始输入分支的实现选择见 `scripts/bench/baseline.py`；当前三个源模型位于 `third_party/paper_baselines/arc_bench/models/hzy_current_baselines/`，自采 HYDRA 的求解入口在 `engines/seed0_local_backbones.py` |

CNN–SNN 外折训练参数在 `configs/modules/phase_hierarchy_20261105.yaml`，训练入口为 `scripts/run_phase_hierarchy_20261105.py`。内折拟合与校准回放在 `scripts/run_folded_calibration_20261105.py`。基线预算在 `third_party/paper_baselines/arc_bench/engines/seed0_correction_protocol.py` 和其导入的 `correction_protocol.py`。ArcNet 公共学习率在 `scripts/bench/baseline.py` 单独设置。ArcNet 与 Wavelet 使用 TensorFlow 环境，其余基线使用 PyTorch 环境。

## 2. 数据如何进入模型

| 路线 | 录波、取窗和数据加载 |
|---|---|
| 自采原生模型 | 原始 NET9770_114 BIN，2 MHz，第 6 号通道 CH6。按人工确认的 462 条录波、156 个工况和既有划分组装。使用冻结候选表定位锚点，从 CH6 重新取值，保留 125,050 个有九周波历史的样本。 |
| 公共原生模型 | 13 个 C3 DAT，1 MHz。原始输入和人工锚点重建见 `scripts/reproduction/public_data.py`。用 `keep.npy` 选出 1,357 个评价锚点；`roles_f0.npz` 至 `roles_f4.npz` 给出训练、测试行号。服务器配置直接读取已对齐的 realtime、fixed20、sogi 三种缓存。公共数据从原始 DAT 重建的入口生成 realtime 表示；另两种前端需配套的已对齐缓存。 |
| 七基线 | 每个模型在 `baseline_inputs/{self,public}/original/<模型>/` 有独立目录。`windows.jsonl` 记录窗口身份，`source_indices.npy` 把窗口映射到 `arrays.json` 中的源数组，`labels.npy`、`groups.npy`、`records.npy` 给出标签、工况和文件。`features/` 保存需要预计算的变换。公共 Wavelet 为 243 个长窗，不能用 CNN–SNN 的 1,357 个锚点作为其分母。 |

自采原始数据准备示例，路径变量分别指向已审核的 462 条清单、候选周波表和新输出目录。公共数据命令和标注清单格式见 [原始数据重建](REPRODUCE.md)。原始 CH0 流程单独保留在该手册。

```bash
python scripts/bench/ch6/self462_extract_20261105.py --manifest "$MANIFEST" --output "$EXTRACTED" --workers 4
python scripts/bench/ch6/assemble_ch6.py --source "$CANDIDATES" --extracted "$EXTRACTED" --output "$SELF_CH6"
python scripts/bench/ch6/assemble_frontends.py --cycles "$SELF_CH6/cycles.csv" --extracted "$EXTRACTED" --output "$FRONTENDS"
```

`self_native`、`self_frontends` 分别指向后两条命令的输出。训练时按录波中的周波索引读取形状为“样本 × 9 周波 × 5 通道 × 64 相位箱”的数组。切换前端时核对周波表，36 维摘要按所选前端重新计算，保存于 `native/summary/<前端>/`。

七基线可直接读取服务器已准备输入。需要从既有源归档重建绑定时，配置 `source_archive` 和 `self_baseline_source`，执行下列命令。它复用经过审核的窗口身份、原始数组及哈希，补齐所选模型的特征缓存。在新机器上，源归档和 `arrays.json` 引用的外部数组也需可读。

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/bench/prepare_baselines.py public --models arc1 hydra
CUDA_VISIBLE_DEVICES=1 python scripts/bench/prepare_baselines.py self --models arc1 hydra
```

将配置中的 `baseline_inputs` 指向新生成的 `outputs/bench/prepared/data`。不同配置可复制到 `configs/local/`，用 `ARC_BENCH_PROFILE=/绝对路径/配置.json` 选择。相对路径以仓库根目录为基准。修改数据或模型实现后使用新的 `output`，以免与前一版本的权重混用。

## 3. 批量训练与评价

```bash
PY=/data/hzy/conda/envs/NILMFormer/bin/python
BENCH=scripts/bench/experiment.py
$PY "$BENCH" list
$PY "$BENCH" audit --models all
$PY "$BENCH" plan --models full fixed no_summary avgpool single sogi --datasets self public --seeds 0 1 2
$PY "$BENCH" run --models full fixed no_summary avgpool single sogi --datasets self public --seeds 0 1 2 --gpu 1
$PY "$BENCH" evaluate --models full fixed no_summary avgpool single sogi --datasets self public --csv outputs/bench/native_metrics.csv
```

`run` 将数据集、模型、种子和外折展开后依次执行。自采有四折，公共有五折。可用 `--folds 0` 验证单折，用不同 GPU 分别运行互不重叠的模型批次。默认种子为 0、1、2。原生模型每个外折完成一次主训练和两次内折训练，输出正仿射校准后的外折预测。所有结构消融均按所选结构重新训练。

```bash
MODELS="arcnet arc1 rwham wavelet fenet hydra fusion"
$PY "$BENCH" run --models $MODELS --datasets self public --corrected --gpu 2
$PY "$BENCH" evaluate --models $MODELS --datasets self public --csv outputs/bench/original.csv
$PY "$BENCH" evaluate --models $MODELS --datasets self public --corrected --csv outputs/bench/corrected.csv
```

普通基线默认只训练 outer。使用 `--corrected` 时依次生成 outer、inner_0、inner_1、corrected。校正头以两个内折留出得分拟合校准参数和动态修正，在外层训练集的正常样本上拟合 PCA 门控，再对外折测试样本作判决。实现文件为 `scripts/bench/correction.py`。上面两条评价命令使用同一批基线模型。

## 4. 查找结果及复核

| 内容 | 相对 `outputs/bench/` 的位置 |
|---|---|
| 逐任务日志 | `logs/<数据集>/<模型>/s<种子>_f<折>/<阶段>.log` |
| 原生模型、预处理、折内校准和预测 | `native/runs/<数据集>/<模型>/s<种子>_f<折>/{outer,calibration}/` |
| 基线及测试预测 | `baseline/<数据集>/original/<模型>/s<种子>/f<折>/outer/{fit,held_predictions.npz}` |
| 校正头和校正后预测 | 同一折的 `corrected/{head.npz,held_predictions.npz}` |
| 评价脚本 | `scripts/bench/evaluate.py` 重组全部外折，`src/arc_model/evaluation/cycle_metrics.py` 计算指标 |

每次评价逐折核对预测文件的索引、顺序和标签，然后把外折留出样本拼回。导出的 CSV 每行对应一个种子，伴随的 `_summary.csv` 给出跨种子均值与样本标准差。单种子标准差留空。Accuracy、Recall、FPR、F1 为 0–1 的比例；`BAcc_condition` 对工况等权，`BAcc_pooled` 对全体样本计算。默认概率阈值 0.5，可显式传 `--threshold 0.8`。基线 margin 先做 sigmoid，阈值 0.5 对应原始 margin 为 0。原生模型和基线可分别用 `--runs-root` 读取兼容布局的已有训练结果。

### 四个补充基线的归档

从 user 的 `paper_seed012_completion_20261201` 导入 ArcNet、Arc-1DCNN、RWHAM 和 Wavelet ResNet50。导入器逐文件比较四个模型的 Python 源码，核对外折预测的样本索引和真实标签，将训练权重复制到本项目。原始归档另有 OOF 汇总时，逐窗口比对原始概率，再复算校正结果。

```bash
python scripts/bench/import_four.py
python scripts/bench/experiment.py evaluate --runs-root outputs/user_four_baselines --datasets public --models arcnet arc1 rwham wavelet --seeds 0 1 2 --threshold .8
python scripts/bench/experiment.py evaluate --runs-root outputs/user_four_baselines --datasets self --models wavelet --seeds 0 1 2 --threshold .8
```

本地权重位于 `outputs/user_four_baselines/<self或public>/original/<模型>/s<种子>/f<折>/outer/fit/`。ArcNet 和 Wavelet 使用 Keras 的 `model.keras`，另两种使用 PyTorch 的 `model.pt`。同一折的 `outer/held_predictions.npz` 保存原始输出。存在校正结果时，`corrected/held_predictions.npz` 保存校正概率，`--corrected` 可直接评价。各文件的源位置、目标位置和 SHA-256 见 `outputs/user_four_baselines/files.csv`。源归档中部分校正头指向访问受限的文件，清单见 `unavailable_heads.csv`。

[逐种子指标](../releases/four_baselines/metrics.csv)纳入两个数据集上覆盖全部外折的种子，包含阈值 0.5 和 0.8。自采 Wavelet 的三个原始输出种子由逐折留出预测汇总，目前没有导入该模型自采队列的校正后结果。重新训练使用前述 `run` 命令。模型大权重留在本机的 outputs 下。
