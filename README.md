# YOLOLearn

这是一个从零开始整理的 YOLO11 桌面物体检测学习项目。项目目标是在本地桌面场景中识别 `cup`、`laptop`、`mouse`、`charger`、`earbuds_case` 和 `power_strip` 六类物体。

这个仓库既保留工程脚本，也保留学习过程：从视频抽帧、LabelImg 标注、半自动预标注、构建 YOLO 数据集，到训练、评估和推理。

## 项目简介

- 基于 Ultralytics YOLO11。
- 使用本地视频抽帧构建小型目标检测数据集。
- 包含从预标注到人工修正的数据迭代流程。
- 已完成 `desktop_v1` 和 `desktop_v2` 两轮训练记录。
- 提供可复用的训练脚本和推理脚本。
- GitHub 发布时默认忽略原始视频、完整数据集、模型权重和训练输出。

## Classes

| 编号 | 类别 |
| --- | --- |
| 0 | `cup` |
| 1 | `laptop` |
| 2 | `mouse` |
| 3 | `charger` |
| 4 | `earbuds_case` |
| 5 | `power_strip` |

## 项目结构

```text
myyolo/
├── configs/
│   └── data.yaml                  # YOLO 数据集配置
├── datasets/
│   └── my_dataset/
│       └── dataset_summary.json   # 可公开的数据集统计摘要
├── docs/
│   ├── DATASET.md                 # 数据集和标注说明
│   ├── EXPERIMENTS.md             # 训练实验记录
│   ├── PUBLISHING.md              # GitHub 发布检查清单
│   └── ROADMAP.md                 # 后续计划
├── pngs/                          # 学习笔记配图和训练图表
├── samples/                       # 少量可公开的演示素材
├── scripts/
│   ├── extract_frames.py          # 视频抽帧
│   ├── prelabel_seed.py           # 种子图片预标注
│   ├── prelabel_remaining.py      # 剩余图片预标注
│   ├── built_dataset.py           # 构建 YOLO 数据集
│   ├── train.py                   # 训练模型
│   ├── predict.py                 # 推理预测
│   ├── count_labels.py            # 统计标注分布
│   ├── count_sessions.py          # 统计 session 分布
│   └── check_env.py               # 检查 Python/PyTorch/CUDA 环境
├── mynotes.md                     # YOLO 学习笔记
├── requirements.txt
└── README.md
```


## QuickStart

创建环境：

```bash
conda create -n yolo python=3.10 -y
conda activate yolo
pip install -r requirements.txt
```

如果需要使用 GPU，建议先安装与自己 CUDA 版本匹配的 PyTorch，再安装本项目其他依赖。

检查环境：

```bash
python scripts/check_env.py
```

## 数据集

YOLO 数据集配置文件：

```bash
configs/data.yaml
```

当前数据集摘要：

| 划分 | 图片数 | 标注框数 |
| --- | ---: | ---: |
| 训练集 | 108 | 596 |
| 验证集 | 19 | 125 |
| 总计 | 127 | 721 |

更多说明见 [docs/DATASET.md](docs/DATASET.md)。

## 训练

使用 `scripts/train.py` 中的默认设置训练：

```bash
python scripts/train.py
```

当前训练脚本默认使用：

```text
models/yolo11n.pt
configs/data.yaml
```

训练输出保存到：

```text
outputs/
```

## 训练结果

当前记录的最佳验证指标：

| 实验 | Precision | Recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: |
| `desktop_v1` | 0.8485 | 0.9151 | 0.9250 | 0.6277 |
| `desktop_v2` | 0.9675 | 0.9734 | 0.9859 | 0.7927 |

实验过程见 [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)。

## 推理预测

推理脚本默认使用：

```text
outputs/desktop_v2/weights/best.pt
```

预测单张图片：

```bash
python scripts/predict.py --source path/to/image.jpg
```

预测图片文件夹：

```bash
python scripts/predict.py --source datasets/labelimg_workspace/seed_images
```

预测视频：

```bash
python scripts/predict.py --source datasets/raw_videos/session_01.mp4
```

使用摄像头：

```bash
python scripts/predict.py --source 0 --show
```

保存预测标签和置信度：

```bash
python scripts/predict.py --source path/to/image.jpg --save-txt --save-conf
```

## 学习笔记

- [mynotes.md](mynotes.md)：YOLO 概念和个人学习笔记。
- [docs/DATASET.md](docs/DATASET.md)：数据集设计和标注规则。
- [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)：实验记录。
- [docs/ROADMAP.md](docs/ROADMAP.md)：后续计划。
- [docs/PUBLISHING.md](docs/PUBLISHING.md)：GitHub 发布检查清单。

## 项目状态

这是一个学习项目，不是生产级检测系统。当前模型基于小型桌面数据集训练，在相似桌面场景中表现较好，但换到其他光照、角度或背景时效果可能下降。

下一步优先事项：

- 修复或重写现有脚本和笔记中的乱码中文注释。
- 增加标注质量检查脚本。
- 增加标注可视化脚本。
- 补充更多 `power_strip` 和遮挡场景样本。
- 加入轻量测试，确保数据集构建和标签检查流程稳定。
