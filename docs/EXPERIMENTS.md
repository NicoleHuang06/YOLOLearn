# Experiment Log

本文档记录模型训练实验，方便把项目当作一个可追踪的学习过程，而不是只留下最终结果。

## Baseline

使用 Ultralytics YOLO11 nano 预训练权重：

```text
models/yolo11n.pt
```

训练任务：

```text
detect
```

数据配置：

```text
configs/data.yaml
```

## 实验对比

| experiment | model | images | epochs setting | best epoch | precision | recall | mAP50 | mAP50-95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `desktop_v1` | YOLO11n | 47 completed images | 100 | 40 | 0.8485 | 0.9151 | 0.9250 | 0.6277 |
| `desktop_v2` | YOLO11n | 127 images | 100 | 33 | 0.9675 | 0.9734 | 0.9859 | 0.7927 |

## desktop_v1

第一版使用少量人工完整标注图片训练，主要目标是得到一个能辅助预标注的初始模型。

用途：

- 验证训练流程是否可跑通。
- 生成 `remaining_images` 的预标注。
- 降低后续人工标注成本。

观察：

- `mAP50` 已经达到可用水平。
- `mAP50-95` 较低，说明框定位质量还有提升空间。
- 数据量较小，容易受验证集划分和个别图片影响。

## desktop_v2

第二版合并了人工完整标注数据和经检查修正的预标注数据，数据量扩展到 127 张。

关键训练设置来自 `outputs/desktop_v2/args.yaml`：

| setting | value |
| --- | --- |
| model | `models/yolo11n.pt` |
| epochs | `100` |
| patience | `20` |
| batch | `8` |
| imgsz | `640` |
| device | `0` |
| workers | `4` |
| seed | `42` |
| optimizer | `auto` |

观察：

- 相比 `desktop_v1`，`desktop_v2` 的 Precision、Recall、mAP50、mAP50-95 都明显提升。
- 最佳 mAP50 出现在第 33 轮附近，说明不一定需要完整跑满 100 轮。
- `power_strip` 的训练样本数相对较少，是后续最值得补数据的类别之一。

## 后续实验建议

1. 增加 `power_strip` 和复杂遮挡场景的数据。
2. 固定一小组公开 demo 图片，用于每次训练后直观看预测效果。
3. 对比 `yolo11n.pt` 和 `yolo11s.pt`，观察精度提升是否值得额外计算成本。
4. 尝试降低 `fliplr` 或关闭不符合真实场景的数据增强。
5. 对不同 `conf` 阈值做推理对比，选择适合实际使用的默认阈值。

## 记录模板

后续新增实验时，可以按下面格式追加：

```text
## desktop_v3

- data:
- model:
- epochs:
- batch:
- imgsz:
- best epoch:
- precision:
- recall:
- mAP50:
- mAP50-95:
- notes:
```
