# GeoINR 1.0 复现实验

本仓库提供 GeoINR 1.0 的独立复现代码和实验结果，涵盖盆地与露头两个案例。全量训练距离、约束损失和地质体积相似度接近论文。交叉验证仍有部分均值及最大折误差未达到原文水平。[完整对照报告](reports/RESULTS.md)

**English summary.** This repository contains a versioned reproduction of the two GeoINR 1.0 case studies. Saved metrics can be verified on a CPU. Training the models from scratch requires an NVIDIA GPU. The report documents the agreement for full-data fits and the remaining differences in cross-validation. [Data provenance in English](data/README.md) · [Checkpoint guide in English](artifacts/README.md)

原文为 Hillier 等人发表于 *Geoscientific Model Development* 的 GeoINR 1.0。代码和数据取自作者公开项目，原始许可随仓库保留。[论文](https://doi.org/10.5194/gmd-16-6987-2023) · [原始项目](https://github.com/MichaelHillier/GeoINR) · [Zenodo 归档](https://zenodo.org/records/8352541) · [许可](licenses/License_en.txt)

| 数据 | 位置 |
|---|---|
| 两个案例的损失、耗时和全量距离 | [指标对照](reports/comparison.csv) |
| 表 2 和附录 C 的 74 折默认范围实验 | [分组汇总](reports/cross_validation.csv) · [逐折结果](reports/folds.csv) |
| 统一扩大 5% 以后重训的 74 折 | [分组汇总](reports/buffer_cv.csv) · [逐折结果](reports/buffer_folds.csv) |
| 随机种子、各版 PyTorch、平滑点数、地表裁切 | [重复分折](reports/seed0_cv.csv) · [两折对照](reports/historical_cv.csv) · [地表裁切](reports/topography_cv.csv) |
| 表 3 和附录 D 的露头实验 | [表 3 对照](reports/cbaf_variants.csv) · [逐轮记录包](artifacts/experiment-records.tar.gz) |
| 图 11 的体积相似度 | [计算结果](reports/volume.json) |
| 242 份模型权重 | [Release 下载](https://github.com/biqibaoPeng/base3-geoinr/releases/tag/geo-inr-reproduction-v1) · [逐文件校验值](artifacts/weights.sha256) |

## 仓库结构

| 目录 | 内容 |
|---|---|
| `data/` | 作者公开代码和地质输入的原始快照、公开训练子集的行号及数据来源说明 |
| `geoinr_repro/` | 数据准备、训练、测距、对照实验、报告生成和归档恢复模块 |
| `scripts/` | 主实验、环境安装和旧环境对照的 Bash 入口 |
| `requirements/`、`licenses/` | 运行依赖和上游许可 |
| `reports/` | 论文对照报告和便于查看的汇总 CSV |
| `artifacts/` | 逐点距离、逐折索引、损失曲线、权重分卷索引与校验清单 |

归档包含 1,498 个原始记录。242 份权重保存在 GitHub Release，下载后按试验目录对应到这些记录。

## 1. 从已保存数据核对指标

这条路径适用于 Windows、macOS 和 Linux。建议使用 Python 3.11 或 3.12，仅需 NumPy。命令从仓库根目录开始运行。

```bash
git clone https://github.com/biqibaoPeng/base3-geoinr.git
cd base3-geoinr
git switch --detach v1.0.0
python -m pip install numpy==1.26.4
python -m geoinr_repro verify
```

这些命令从逐点距离、层位编号和分折清单重算距离均值、范围和报告，并核对训练损失是否来自最后一轮。基线距离还用原作者的测距函数和 PyVista 0.33.2 复算过，76 个模型的平均距离差异最大约 0.000495 m。[复算记录](reports/recheck.csv)

核对程序会先解开记录包，并将复算结果写入 `verified/`。需要载入模型或进行完整的权重校验时，在仓库根目录运行下面的命令。下载文件暂存在 `release-assets/`，解包至 `verified/` 中相应的试验目录。若已手动下载到同一目录，给第一条命令加 `--offline` 即可。各压缩包和每份权重分别进行 SHA-256 校验。

```bash
# 仅恢复表 2 的两份全量模型
python -m geoinr_repro.artifacts.restore_weights --model paper/i/weights.pt --model paper/iu/weights.pt

# 恢复全部 242 份权重并核对
python -m geoinr_repro.artifacts.restore_weights
python -m geoinr_repro verify --weights
```

如果只需重算图 11，可以使用归档中的体素预测，无需重新训练。准备 Gocad 参考网格后运行以下命令，复算结果会写入 `verified/volume.json`。[参考文件说明及校验值](data/README.md)

```bash
python -m geoinr_repro restore-records
python -m geoinr_repro.evaluation.volume --run-directory verified --refs refs
```

## 2. 在 GPU 上从头训练

主实验环境为 Linux、Python 3.12.3、PyTorch 2.8.0+cu128 和 NVIDIA RTX 3090。驱动须支持 CUDA 12.8。建议预留至少 10 GB 磁盘空间。下面命令使用已在系统中配置好的 Python 3.12。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()'
bash scripts/run.sh
```

`scripts/run.sh` 调用 `scripts/setup.sh` 校验并解开仓库内的 `data/geoinr-upstream.tar.gz`，在 `orig/` 保留原始文件，在 `work/` 安装两处兼容性改动，安装 [Python 依赖](requirements/train.txt)，再生成论文点数的层内数据。图 11 的公开 Gocad 参考模型由 [reference.py](geoinr_repro/data/reference.py) 获取指定 Voxet 文件，来源为[加拿大地质调查局 Open File 8969](https://doi.org/10.4095/331747)。这一步需要访问参考数据的下载端点。若网络不支持字节范围请求，可从同一公开归档手动提取 `Gocad/Voxet/` 中的 `.vo` 和 `Strat_code@@` 两个文件到 `refs/`，保留原文件名。

训练流程会运行表 3 与附录 D、表 2 的全量模型、种子 42 的 2／5／10／20 折实验，以及网格延伸和严格平滑点数的对照。盆地案例每次训练 5,000 轮，露头案例每次训练 2,000 轮。完整实验需要数小时。训练结果写入根目录的 `paper/`、`results/`、`archive/` 和 `grid5000/`，已发布的结果由记录包恢复到 `verified/`。

### 单独执行或续跑

只准备环境和数据时可运行 `bash scripts/setup.sh`。主实验的单项运行示例如下。训练完成的折会从磁盘读取，未保存训练记录的折会从头训练。先确认没有同名训练正在写入目录。

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD:$PWD/work" OMP_NUM_THREADS=4 MPLBACKEND=Agg
export OUT=paper
python -u -m geoinr_repro.training.basin i iu
python -u -m geoinr_repro.evaluation.evaluate i iu
python -u -m geoinr_repro.experiments.cv 2  # 先完成两折并保存
python -u -m geoinr_repro.experiments.cv    # 复用两折，继续其余三组
python -u -m geoinr_repro.evaluation.extended
python -m geoinr_repro.reporting.report --partial
```

露头案例可通过 `python -u -m geoinr_repro.training.outcrop 6 6n` 单独运行表 3。参数 `6` 为无产状组，`6n` 为有产状组。省略参数会继续运行 16、26 和 45 个界面点的附录 D 对照。需要在上述目录单独重跑图 11 时，先准备 `refs/`，再使用盆地全量加层内点模型。

```bash
python -u -m geoinr_repro.data.reference
OUT=paper python -u -m geoinr_repro.evaluation.evaluate iu
python -m geoinr_repro.evaluation.volume
```

### 扩大范围、数据版本与数值对照

先跑完默认网格交叉验证，使 `paper/` 中具有全部分折清单，并保持上述环境已激活。

```bash
unset OUT SEED UNITS GEOINR_ARCHIVE GEOINR_EXACT_GRID GEOINR_FOLD_COUNTS
python -u -m geoinr_repro.experiments.buffer_cv
SEED=0 python -u -m geoinr_repro.experiments.split_repeat
GEOINR_EXACT_GRID=1 GEOINR_FOLD_COUNTS=2 python -u -m geoinr_repro.experiments.buffer_cv
python -u -m geoinr_repro.experiments.unit_source_cv
python -u -m geoinr_repro.evaluation.topography_cv
python -m geoinr_repro.data.split_audit
python -m geoinr_repro.data.split_match
python -u -m geoinr_repro.experiments.published
```

[buffer_cv.py](geoinr_repro/experiments/buffer_cv.py) 在每个坐标轴的两端各扩展该轴跨度的 5%，重新均匀采样全局平滑点并训练。种子 0 独立重复两折和五折，用于评估随机划分的影响。[unit_source_cv.py](geoinr_repro/experiments/unit_source_cv.py) 在相同界面切分中恢复被排除的 50 条层内记录。[topography_cv.py](geoinr_repro/evaluation/topography_cv.py) 以 Gocad 网格各列的最高有效体素近似地表，裁切曲面后重算测试点距离。[published.py](geoinr_repro/experiments/published.py) 使用公开训练子集，补集用于一次独立测试。

### 旧版 PyTorch 与 CPU 对照

`scripts/legacy.sh` 安装独立的 Python 3.8、PyTorch 1.10.2、CUDA 11.3 和 PyVista 0.33.2 环境，并运行表 3 的旧版 GPU 对照。历史依赖从脚本列出的镜像获取，训练和测距分别使用相应环境。

```bash
bash scripts/legacy.sh
source .venv/bin/activate
export PYTHONPATH="$PWD:$PWD/work" OMP_NUM_THREADS=4 MPLBACKEND=Agg
(
  export LD_LIBRARY_PATH="$PWD/legacy/env/lib:${LD_LIBRARY_PATH:-}"
  legacy/env/bin/python -u -m geoinr_repro.evaluation.recheck
  legacy/env/bin/python -u -m geoinr_repro.experiments.legacy_graph train
  legacy/env/bin/python -u -m geoinr_repro.experiments.upstream_fold train i
  legacy/env/bin/python -u -m geoinr_repro.experiments.upstream_fold train iu
)
python -u -m geoinr_repro.experiments.legacy_graph eval
python -u -m geoinr_repro.experiments.upstream_fold eval i
python -u -m geoinr_repro.experiments.upstream_fold eval iu
```

表 3 的 CPU 对照复用同一初始权重。现代环境下运行 `python -u -m geoinr_repro.training.cpu_check`，在旧版环境中使用 `legacy/env/bin/python -u -m geoinr_repro.training.cpu_check` 并按上文设置 `LD_LIBRARY_PATH`。执行 `bash scripts/thread_control.sh` 可复跑 2 至 8 线程的成对对照。完成主实验、旧版实验和 CPU 对照后，`python -m geoinr_repro.evaluation.terminal` 可用固定权重复算表 3 损失。

公开子集的 CPU 训练可用 `python -u -m geoinr_repro.training.cpu_basin i ftz`，每 50 轮写入一次检查点。归档实验在第 1,600 轮从单线程切换为六线程，通过设置 `BASIN_CPU_THREADS=6` 续跑；完成后用下面的方式测距。

```bash
python -u -c 'import torch, runpy; assert torch.set_flush_denormal(True); runpy.run_module("geoinr_repro.evaluation.cpu_distance", run_name="__main__")' published_cpu_ftz/i
```

## 3. 复现口径与已知差异

- 主实验使用 4,708 个界面点。公开层内数据有 11,320 条，论文载明 11,270 条。按深部层位与界面空间对应关系排除 50 条，并保留作者发布子集的全部样点。论文的完整行号清单未公开。[排除行号](reports/excluded.csv)
- 作者采样函数接收 5,000 点，三轴取整后产生 4,914 点。严格 5,000 点的补充对照按最接近原格网比例的整数格网重新取样。
- 留出测点与训练折所确定等值面的绝对最近距离，以 7 个界面等权计算折均值，再对每折等权汇总。主实验使用种子 42，论文的实际分折索引未公开。另取作者训练子集的补集完成独立留出测试。
- 图 11 的相似度按公开参考网格的共同有效区域计算。体积加权为 97.21%，按有效节点计数为 97.46%，原文为 96%。论文的比较掩膜和重采样过程未公开。
- 原文用 RTX 2080 Ti，主实验使用 RTX 3090，并包含合并计算和 CUDA Graph。耗时记录反映各自实际环境。复现损失取末轮更新前，距离使用末轮更新后的权重。
- 孤立观测点 3519 对部分交叉验证折的影响较大。默认与扩大范围结果都保留了该点和其余测试点。扩大范围后部分折均值接近原文，八组的均值及范围仍无法同时匹配。[逐点核对](reports/cv_dominant.csv)

每组 `train.json` 和 `eval.json` 保存运行指标，`curve.npy` 或 `curve.json` 保存逐轮损失，`split.npz` 保存训练和测试行号，`distances.npz` 保存测点行号、层位、等值面值与距离。行号、折编号均从 0 开始。

## 4. 引用与许可

引用本仓库的代码或复现实验结果时，使用版本标签 `v1.0.0` 和机器可读的引用信息。介绍 GeoINR 方法时，请同时引用 Hillier 等人的原论文。[本仓库引用信息](CITATION.cff) · [GeoINR 原论文](https://doi.org/10.5194/gmd-16-6987-2023)

本仓库编写的复现代码使用 MIT 许可。上游代码和数据沿用其各自的来源与许可，原始声明保留在快照和 `licenses/`。图 11 使用的参考网格由加拿大地质调查局发布。[复现代码许可](LICENSE) · [上游许可](licenses/License_en.txt) · [数据来源](data/README.md)
