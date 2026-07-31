# Dataset Notes

本文档记录本项目的数据来源、类别设计、标注格式和公开仓库中的数据处理原则。

## 任务目标

本项目训练一个桌面场景下的 6 类目标检测模型，目标是识别常见桌面物体：

| id | class |
| --- | --- |
| 0 | `cup` |
| 1 | `laptop` |
| 2 | `mouse` |
| 3 | `charger` |
| 4 | `earbuds_case` |
| 5 | `power_strip` |

## 数据来源

数据来自本地拍摄的桌面视频。原始视频经过抽帧后，筛选出适合标注的关键帧，再使用 LabelImg 标注为 YOLO 检测格式。

公开仓库默认不提交原始视频、完整图片集和标注工作区，只保留数据集统计和脚本。这样可以保护本地拍摄内容，也避免仓库体积过大。

## 当前数据规模

当前最终训练数据集统计来自 `datasets/my_dataset/dataset_summary.json`：

| split | images | boxes |
| --- | ---: | ---: |
| train | 108 | 596 |
| val | 19 | 125 |
| total | 127 | 721 |

按类别统计：

| class | train boxes | val boxes |
| --- | ---: | ---: |
| `cup` | 107 | 18 |
| `laptop` | 109 | 19 |
| `mouse` | 116 | 18 |
| `charger` | 132 | 34 |
| `earbuds_case` | 91 | 18 |
| `power_strip` | 41 | 18 |

## 数据划分

当前按 session 划分训练集和验证集：

| split | sessions |
| --- | --- |
| train | `session_01`, `session_02`, `session_03`, `session_04` |
| val | `session_05`, `session_06` |

按 session 划分可以减少同一段视频相邻帧同时出现在训练集和验证集里，从而让验证结果更接近真实泛化能力。

## YOLO 标签格式

每张图片对应一个同名 `.txt` 标签文件：

```text
class_id x_center y_center width height
```

其中：

- `class_id` 是类别编号，从 0 开始。
- `x_center` 和 `y_center` 是归一化后的中心点坐标。
- `width` 和 `height` 是归一化后的框宽高。
- 坐标范围应在 `0.0` 到 `1.0` 之间。

示例：

```text
0 0.5123 0.4381 0.1205 0.2214
3 0.7021 0.6642 0.1840 0.0992
```

## 标注原则

- 框尽量贴近物体外边缘。
- 被遮挡但仍能明确判断类别的物体可以标注可见部分。
- 类别不确定时先不要标，避免给模型加入噪声。
- 线缆和充电器容易混在一起时，优先框主体明显的充电器部分。
- 插排 `power_strip` 数量较少，后续应优先补充更多样本。

## 公开仓库策略

推荐提交：

- `configs/data.yaml`
- `datasets/my_dataset/dataset_summary.json`
- `docs/DATASET.md`
- 数据处理和训练脚本
- 少量不敏感 demo 图片

推荐忽略：

- `datasets/raw_videos/`
- `datasets/extracted_frames/`
- `datasets/labelimg_workspace/`
- `datasets/my_dataset/images/`
- `datasets/my_dataset/labels/`
- `datasets/my_dataset/dataset_manifest.csv`

`dataset_manifest.csv` 含本机绝对路径，不适合直接公开。
