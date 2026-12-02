# 在另一台 Linux 机器复现实验

从 GitHub 检出仓库，在仓库根目录执行命令。实验有两个入口：独立表 04 使用 `table04.py`，七个基线的原始输入及输出校正使用 `experiment.py`。前者复现三种子独立重训、阈值 0.5 的实验。阈值 0.8 的冻结权重消融属于另一张表。

## 1. 选择随数据交付的文件

| 目的 | 从项目维护者领取 | 得到的输入 |
|---|---|---|
| 从原始波形重建表 04 | 自采 462 条 NET9770_114 BIN、公共 13 份 C3 DAT、`arc_table04_protocol_20261203/`（约 21 MiB） | 自采 CH6，125,050 窗、4 折；公共 C3，1,357 窗、5 折。每种前端均使用同一库的相同评价身份。 |
| 从原始波形重建七基线 | 两库原始文件和 `arc_baseline_protocol_20261203/`（约 1.2 GiB） | 各骨干自己的保留窗口、原始输入及训练折内校正。同一录波在不同窗长模型中的窗口数可以不同。 |
| 直接从冻结输入重训或核对历史结果 | `arc_reproduction_inputs_20261203/` 整个目录（约 43 GiB） | 两库的已核对输入、标注、索引、特征缓存。这个包本身即可训练，无需原机器的路径、历史权重或预测。 |

原始 DAT 放在同一个目录。BIN 可放在子目录中，保留唯一文件名。人工标注随数据私下交付。包的版本校验值在 `releases/reproduction/`。普通 Git 克隆足以取得本手册所列的程序。

## 2. 准备环境

原始 CH6 和公共 RCR 数据准备使用 Python 3.12 和仓库根目录的 `requirements-verified.txt`。独立表 04 的归档训练使用另一套 PyTorch 环境。ArcNet 和 Wavelet 的模型训练使用 TensorFlow。三套环境的路径都由接手者设置。以下是原实验对应的安装方式，CUDA wheel 需与本机驱动兼容。

```bash
python3.12 -m venv .venv-data
.venv-data/bin/python -m pip install -r requirements-verified.txt
.venv-data/bin/python -m pip install -e . --no-deps

python3.12 -m venv .venv-torch
.venv-torch/bin/python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu132
.venv-torch/bin/python -m pip install -r configs/bench/environments/torch.txt
.venv-torch/bin/python -m pip install -e . --no-deps

python3.10 -m venv .venv-tf
.venv-tf/bin/python -m pip install -r configs/bench/environments/tf.txt
DATA_PY="$PWD/.venv-data/bin/python"
TORCH_PY="$PWD/.venv-torch/bin/python"
TF_PY="$PWD/.venv-tf/bin/python"
GPU=0
```

## 3. 直接使用冻结数据包

```bash
DATA=/path/to/arc_reproduction_inputs_20261203
WORK=/path/to/new-run
"$DATA_PY" scripts/bench/configure_dataset.py --data "$DATA" --work "$WORK" \
    --torch-python "$TORCH_PY" --tf-python "$TF_PY" --gpu "$GPU"
export ARC_BENCH_PROFILE="$WORK/profile.json"
"$DATA_PY" scripts/bench/experiment.py audit --models all
```

配置器先核对整个数据包的 SHA-256。原始数组通过内容散列寻址，移动整个包后可在新的工作目录重新配置。`audit` 检查保留样本的外折覆盖和录波、工况隔离。训练只写入工作目录。CPU 单独核对划分时可省略 `--gpu`。

### 表 04：六方案 × 两库 × 三种子

```bash
"$TORCH_PY" scripts/bench/table04.py --gpus "$GPU" --out "$WORK/table04"
"$TORCH_PY" scripts/bench/table04.py --summarize-only --out "$WORK/table04"
```

在多 GPU 主机上可使用 `--gpus 0,1`。每个外折按独立表 04 的规则完成两次内折拟合、一次外折拟合和仿射校准，共 162 个外折。结果在 `TABLE04_INDEPENDENT.csv`，对照文件为 `releases/user_table04/metrics.csv`。每折保留测试索引、标签、原始与校正分数、折入校准后的权重，以及内折留出分数。单折试跑可使用：

```bash
CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=4 "$TORCH_PY" scripts/bench/table04.py \
    --out "$WORK/table04" --worker --dataset public --exp rcr_pll --seed 0 --fold 0
```

### 七个基线：训练、校正、评价

```bash
models=(arcnet arc1 rwham wavelet fenet hydra fusion)
"$DATA_PY" scripts/bench/experiment.py run --models "${models[@]}" \
    --datasets self public --seeds 0 1 2 --gpu "$GPU" --corrected
"$DATA_PY" scripts/bench/experiment.py evaluate --models "${models[@]}" \
    --threshold 0.8 --csv "$WORK/raw_08.csv"
"$DATA_PY" scripts/bench/experiment.py evaluate --models "${models[@]}" \
    --threshold 0.8 --corrected --csv "$WORK/corrected_08.csv"
```

阈值 0.5 的表将两条评价命令中的阈值和输出文件名一起改为 0.5。每个模型在自己的窗口上训练；校正使用该骨干内折的留出分数，外折测试身份与原始判决逐行配对。历史归档缺项及可比范围见[实验核查](USER_EXPERIMENT_AUDIT.md)。

## 4. 从原始录波开始

**表 04。** 下列命令读取原始文件，重建 RCR、固定 20 ms 和 SOGI 输入。程序用冻结候选表匹配 CH6 锚点，对照发布的散列检查相位张量、掩码、公共折索引及公共双前端。工作目录须为新目录。

```bash
"$DATA_PY" scripts/bench/raw_table04.py --protocol /path/to/arc_table04_protocol_20261203 \
    --bin-root /path/to/self-BIN --dat-root /path/to/public-C3 --workers 4 \
    --work /path/to/new-native
export ARC_BENCH_PROFILE=/path/to/new-native/profile.json
"$TORCH_PY" scripts/bench/table04.py --gpus "$GPU" --out /path/to/new-native/results
```

**七基线。** 先登记本机 GPU，再为每个数据集各运行一次重建。可用 `--models arc1` 等参数先做单模型。自采会按模型顺序重读 CH6，原始 BIN 合计约 369 GB；若已有冻结输入，使用第 3 节能省去这一步。

```bash
WORK=/path/to/new-baselines
"$DATA_PY" scripts/bench/configure_dataset.py --raw-baselines "$WORK/inputs" --work "$WORK" \
    --torch-python "$TORCH_PY" --tf-python "$TF_PY" --gpu "$GPU"
export ARC_BENCH_PROFILE="$WORK/profile.json"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU"
PROTO=/path/to/arc_baseline_protocol_20261203
"$TORCH_PY" scripts/bench/baseline_raw.py public --protocol "$PROTO" --raw /path/to/public-C3 \
    --runtime "$WORK/runtime.json" --output "$WORK/inputs"
"$TORCH_PY" scripts/bench/baseline_raw.py self --protocol "$PROTO" --raw /path/to/self-BIN \
    --runtime "$WORK/runtime.json" --output "$WORK/inputs"
```

随后执行第 3 节的七基线训练、校正及评价命令。此入口保留审核过的切窗及内外折，重新读取波形并计算 36 维动态量，逐窗核对其起止位置，以冻结参考检查浮点误差。用于模型的保留输入按实际行顺序与发布的 SHA-256 对照。原始数组的未入选行无需重建。公共 FENet 使用该实验的公共 RGB 变换。自采 FENet、HYDRA、RWHAM 和 Wavelet 另外生成各自的特征缓存。

### 已执行的复现核验

在独立检出目录中，从交付包重训表 04 的公共 RCR、公共 SOGI 和自采 RCR 各一个外折（均为 seed 0、fold 0）。测试索引、标签、原始 logits 和仿射校正 logits 全部逐元素相同。用归档的 162 个外折预测重新评价，导出 CSV 与 `releases/user_table04/metrics.csv` 逐字节相同。

公共七基线从 13 份原始 DAT 重建后，七种骨干的保留输入均与归档散列一致。公共 HYDRA 从相同的 50 kHz 窗重新在 GPU 上计算 1,024 维特征时，本机实测最大绝对差约 0.00134。需要历史特征逐值一致时用第 3 节的冻结数据包。重建特征收据的 `matches_archived_x` 给出本次计算是否逐字节一致。

自采核验从一条实际 BIN 重新提取 CH6，并用已有的 462 份逐录波提取结果重新组装三种前端；输入张量与冻结版本一致。七基线在同一条自采 BIN 上分别验证了各自保留窗口的波形输入。以上覆盖输入重建、分组与训练抽验，尚未在第二台机器上从全部原始 BIN 重训所有模型。

## 5. 定位代码和分发数据

| 环节 | 文件 |
|---|---|
| 读取 CH6，RCR、固定窗、SOGI，九周波历史 | `scripts/bench/ch6/self462_extract_20261105.py` |
| 匹配自采候选周波，组装三种前端 | `scripts/bench/ch6/assemble_ch6.py` 和 `assemble_frontends.py` |
| 从原始公共 C3 重建 RCR、表 04 的固定窗和 SOGI | `scripts/reproduction/public_data.py`、`scripts/bench/public_table04_frontends.py` |
| 七基线波形预处理、动态量与原始数组核验 | `scripts/bench/baseline_raw.py`、`third_party/paper_baselines/arc_bench/data/` |
| 模型、校正和指标 | `scripts/bench/table04.py`、`variants.py`、`baseline.py`、`correction.py`、`evaluate.py`；模型定义和参数位置见[实验运行手册](EXPERIMENTS.md)。 |

维护者可在原服务器按下列命令导出相同版本。接手者从第 2 节开始。公开仓库只保存程序、配置、指标和校验值，私有录波与逐录波标注随数据交付。

```bash
# 仅在维护者的归档服务器运行，选择新的目标目录
A=/data/hzy/experiments/ARC_model/outputs
U=/home/user/arc-training/project/artifacts/supplementary_ablations_20261130
python3 scripts/bench/export_dataset.py --annotations "$A/reproduction_inputs_20261114" \
    --candidates "$A/self462_1m_baselines_20261105/cycles.csv" \
    --corrected-cache "$U/core_ablations_hzy_summary_fixed_20261201/cache" --destination "$DATA"
python3 scripts/bench/export_protocol.py table04 --data "$DATA" --out /path/to/table04-protocol
"$DATA_PY" scripts/bench/export_protocol.py baselines --data "$DATA" --out /path/to/baseline-protocol
```
