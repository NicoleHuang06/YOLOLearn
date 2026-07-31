# YOLO学习笔记

## 环境配置

## 一、推理

#### 1、推理输入源 source
- 单张图片
- 图片文件夹
- 视频文件
- 摄像头，source=0
- 网络视频流

#### 2、模型任务类型
- detect：目标检测
- segment：实例分割
- classify：图像分类
- pose：关键点检测
- obb：旋转框检测

同一个任务模型可以接收图片、视频、摄像头等输入源。

#### 3、预测选项
**常用推理参数：**
- `source`：输入图片、视频、目录或摄像头
- `model`：模型权重路径
- `conf`：置信度阈值
- `iou`：NMS 的 IoU 阈值
- `imgsz`：推理图像尺寸
- `device`：使用 CPU 或哪张 GPU
- `max_det`：单张图片最多保留多少个检测框
- `stream=True`：逐帧返回结果，适用于视频和摄像头
- `save=True`：保存可视化结果
- `show=True`：显示结果窗口
- `line_width`：检测框线宽

#### 4、推理结果 Results

```python
results = model.predict(...)
result = results[0]
```
- result.boxes.xyxy：边界框坐标
- result.boxes.cls：类别编号
- result.boxes.conf：置信度
- result.names：类别编号到名称的映射
- result.plot()：把检测框画到图片上
- result.save()：保存结果


## 二、训练
> - `weights/best.pt`：验证集指标最好的权重，通常用于最终推理。即训练好的模型。
> - `weights/last.pt`：最后一个 epoch 的权重，可用于继续训练

#### 1、数据集构成
![alt text](pngs/数据集构成.png)
##### （1）`mytrain.py`
##### （2）数据集配置文件
```yaml
path: .../my_dataset

train: images/train
val: images/val
test: images/test

names:
  0: cup
  1: mouse
  2: phone
```
##### （3）数据集文件夹：图片和标签必须同名，如`images/train/001.jpg`&
`labels/train/001.txt`
```text
my_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── data.yaml
```

**YOLO检测标签格式**：`class_id` `x_center` `y_center` `width` `height`，这些坐标通常经过归一化，范围在 0～1

#### 2、Labelimg：可视化标签
单独建一个conda环境，适配`python 3.8`
要素：
- 图片文件夹路径
- classes.txt路径
- 标签文件夹路径

#### 3、如何让训练跑得更快
##### （1）训练效率：
 - CPU：承担少部分计算
 - cuda：承担大部分计算
 - 内存：存储数据配合CPU
 - 显存：存储数据配合cuda
 ![alt text](<pngs/良好训练效率下的各硬件状态.png>)

##### （2）效率参数设置:
 - `imgsz`：模型输入图像尺寸（32的倍数，常用320、512、640、960）
    - 尺寸减小：训练更快、显存占用更低，但小目标可能更难检测
    - 尺寸增大：可能改善小目标，但训练更慢、显存占用更高
 - `batch`：批量，一个批次打包多少张图片。`batch=-1`时YOLO会自动寻找最优批次大小（估计）![alt text](<pngs/batch对显存占用和训练效率的影响.png>)
 - `cache`（缓存）：
    - cache=False：按需读取图片，最节省系统内存。
    - cache="ram"：把数据缓存到系统内存，速度快，但只适合数据集能够放进 RAM 的情况。
    - cache="disk"：缓存到磁盘，内存压力较低，速度通常低于 RAM 缓存。
 - `workers`：用于读取和预处理数据的工作进程数量。增大worker能提高数据加载速度，但也会增加系统内存和进程开销![alt text](<pngs/workers对内存占用和训练效率的影响.png>)

## 三、动手训练
#### 1、优先寻找现成的数据集

#### 2、获取图片
  - `RoboFlow`
  - `Kaggle`
  下载YOLO格式的zip后放进`dataset`文件夹

  或者：自己拍摄视频存在`videos`文件夹，vibe coding一个自动提取帧的脚本，保存在`images`文件夹

#### 3、获取标签
  新建`labels`文件夹，新建`classes.txt`文件
  用`labelimg`进行可视化标签

  `半自动标注`：用小型数据集预测伪标签，再手动调整伪标签

#### 4、划分数据集
`训练集`（70%—80%）、`验证集`（10%—20%）、`测试集`（10%—20%）

#### 5、训练参数
**常用训练参数：**
- `data`：数据集 YAML 路径
- `model`：预训练权重或模型结构
- `epochs`：最大训练轮数
- `imgsz`：输入图像尺寸
- `batch`：每个批次的图片数量
- `device`：训练使用的设备
- `workers`：数据加载工作进程数
- `cache`：数据缓存方式
- `patience`：验证指标长期不提升时提前停止
- `optimizer`：优化器
- `lr0`：初始学习率
- `seed`：随机种子
- `project`：训练输出的项目目录
- `name`：本次实验的名称
- `resume`：是否从上一次训练继续

#### 6、数据增强

常见增强：
- 水平翻转
- 缩放和平移
- 色彩和亮度变化
- Mosaic
- MixUp

增强应符合真实应用场景。
方向敏感、文字类或工业场景不能盲目使用翻转。

## 四、验证

#### 1、对`验证`的粗糙理解：
给模型的预测结果打分，与真实结果（标签）对比，得到**相似度**

#### 2、Intersection over Union (IoU) 算法
***用于评价相似度的公式：***
$$
IoU = \frac{S_{交集}}{S_{并集}}
$$
设置IoU阈值，区分预测是否正确

#### 3、验证指标
- `TP`：True Positive，真正例，即正确的预测结果
- `FP`：False Positive，假正例，即错误的预测结果
- `FN`：False Negative，假负例，即未找到的真实结果

- `Precision`：$P=\frac{TP}{TP+FP}=\frac{正确预测}{预测总数}$
- `Recall`：$R=\frac{TP}{TP+FN}=\frac{正确预测}{真实总数}$
- `F1 score`：$F1=\frac{2*P*R}{P+R}$

#### 4、推理后处理
后处理三连：
- `去弱 conf`：confidence置信度，把概率低于conf值的框过滤掉
- `去重 nms`：过滤掉重复的预测结果（用iou阈值排除多余的预测结果）
```bash
验证时的 IoU：
判断预测框能不能匹配真实框

NMS中的 IoU：
判断两个预测框是不是重复
```
- `限量 max_det`：限制预测总数

#### 5、P、R、F1随conf的变化趋势
![alt text](pngs/不同conf绘制出的P、R、F1曲线趋势.png)

**conf的选择：** 要兼顾P和R，可以选一个让F1最高的conf

#### 6、目标检测领域的两个重要指标

##### （0）PR曲线和AP
- PR 曲线为不同置信度阈值下 P-R 点的连线，曲线与坐标轴围成的面积即为该类别的`平均精度 AP`。
- `AP`的面积可简单理解为取决于P曲线与R曲线的交点高度。![alt text](pngs/AP与P、R曲线的关系.png)

##### （1）mAP50
`mAP50`：在 IoU 阈值为 0.50 时：
1. 计算每个类别的 AP
2. 再对所有类别的 AP 求平均

##### （2）mAP50-95
`mAP50-95`：分别在以下 IoU 阈值计算 AP：

0.50、0.55、0.60、……、0.95

再对这些 IoU 阈值和所有类别取平均。

mAP50-95 更严格，更能反映检测框定位质量。

##### （3）适应度fitness
适应度加权规则：训练验证阶段输出的四项指标（*P、R、mAP50、mAP50-95*）取**加权平均**得到适应度 fitness，默认权重为 0.0、0.0、0.1、0.9，优先侧重 MAP 50-95。
注意：`fitness`是框架内部用于比较训练结果的综合指标。具体加权公式可能随 Ultralytics 版本和任务类型发生变化，因此需要结合当前安装版本的实现查看。

#### 7、训练损失

- `box_loss`：反映预测框位置与真实框位置的误差。
- `cls_loss`：反映预测类别与真实类别的误差。
- `dfl_loss`：用于提高边界框定位精度的分布式回归损失。

Loss下降通常表示模型正在学习，但不能只看训练 Loss，还要同时观察验证集指标。

#### 8、欠拟合与过拟合

##### （1）欠拟合
- 训练集表现差
- 验证集表现也差
- 可能是训练不足、数据质量差、模型容量不足或参数不合适

##### （2）过拟合
- 训练集继续改善
- 验证集指标停止提升或下降
- 可能需要增加数据、减少 epoch、改善数据增强或重新划分数据集

#### 9、混淆矩阵

混淆矩阵用于统计真实类别与预测类别之间的对应关系。

- 对角线：预测正确
- 非对角线：类别混淆
- 真实类别 → background：漏检 FN
- background → 预测类别：误检 FP

作用：
1. 找出容易混淆的类别
2. 判断哪些类别经常漏检
3. 判断哪些类别经常误检
4. 指导后续补充数据和修正标注

#### 10、错误分析

训练后分别整理：

- False Positive：误检
- False Negative：漏检
- 小目标
- 遮挡目标
- 暗光场景
- 运动模糊
- 复杂背景
- 相似类别

根据错误原因决定是补数据、改标签、调阈值、增大 imgsz，
还是更换模型。