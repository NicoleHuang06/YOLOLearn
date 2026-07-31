"""
训练桌面六分类目标检测模型 desktop_v2。

运行方法：

    conda activate yolo
    cd D:\\hsf\\CV\\myyolo
    python scripts\\train.py

当前数据集类别：

    0: cup
    1: laptop
    2: mouse
    3: charger
    4: earbuds_case
    5: power_strip

当前数据划分：

    train：37 张图片
    val：10 张图片

说明：

    本脚本使用 models/yolo11n.pt 作为预训练权重，
    在自己的桌面六分类数据集上进行微调。

    这不是模型权重完全随机初始化的“从零训练”。
    对当前只有 47 张完整标注图片的数据集来说，
    使用预训练权重更容易训练出可用的第一版模型。
"""

from pathlib import Path

from ultralytics import YOLO


# ============================================================
# 1. 获取项目根目录
# ============================================================
#
# 当前脚本位于：
#
# D:/hsf/CV/myyolo/scripts/train.py
#
# __file__：
#     表示当前 Python 文件的路径。
#
# Path(__file__).resolve()：
#     得到当前文件的绝对路径。
#
# parents[0]：
#     scripts 文件夹。
#
# parents[1]：
#     项目根目录 myyolo。
#
# 因此 PROJECT_ROOT 最终是：
#
# D:/hsf/CV/myyolo
PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ============================================================
# 2. 设置训练所需文件路径
# ============================================================

# YOLO11n 官方预训练模型。
#
# n 表示 nano，是 YOLO11 中较小的模型，
# 训练速度快、显存占用低，适合第一版实验。
MODEL_PATH = PROJECT_ROOT / "models" / "yolo11n.pt"


# 数据集配置文件。
#
# data.yaml 中保存：
# 1. 训练集路径；
# 2. 验证集路径；
# 3. 六个类别的名称和编号。
DATA_YAML_PATH = PROJECT_ROOT / "configs" / "data.yaml"


# 所有训练结果的保存根目录。
#
# 本次训练结果会保存到：
#
# outputs/desktop_v2
OUTPUT_PROJECT = PROJECT_ROOT / "outputs"


# 本次实验名称。
#
# 后续第二版可以改成：
#
# desktop_v2
EXPERIMENT_NAME = "desktop_v2"


# ============================================================
# 3. 设置训练参数
# ============================================================

# 最多训练 100 轮。
#
# 一轮 epoch 表示模型完整看过一次训练集。
EPOCHS = 100


# 输入模型前，图片会按照该尺寸缩放。
#
# 640 是 YOLO 目标检测中常见的输入尺寸。
IMAGE_SIZE = 640


# 每次同时送入显卡训练的图片数量。
#
# 你的显卡约有 12 GB 显存，
# 第一版先使用 batch=8，比较稳妥。
BATCH_SIZE = 8


# 使用第 0 块 NVIDIA GPU。
#
# 你的电脑只有一块独立显卡，因此编号为 0。
DEVICE = 0


# 数据读取进程数量。
#
# workers 越大不一定越好。
# Windows 第一版先使用 4。
WORKERS = 2


# 提前停止训练的等待轮数。
#
# 如果验证指标连续 20 轮都没有改善，
# 训练会提前结束，不一定必须跑满 100 轮。
PATIENCE = 20


# 固定随机种子。
#
# 使用同一个随机种子，有助于让多次实验的结果
# 更容易比较，但不能保证所有结果完全相同。
SEED = 42


def check_training_files() -> None:
    """
    在开始训练前检查关键文件是否存在。

    这样如果模型路径或 data.yaml 路径写错，
    程序会直接给出清楚的错误信息，
    而不是等训练框架内部报出很长的错误。
    """

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "没有找到预训练模型。\n"
            f"预期路径：{MODEL_PATH}"
        )

    if not DATA_YAML_PATH.exists():
        raise FileNotFoundError(
            "没有找到数据集配置文件。\n"
            f"预期路径：{DATA_YAML_PATH}"
        )

    # 如果 outputs 文件夹不存在，就自动创建。
    OUTPUT_PROJECT.mkdir(parents=True, exist_ok=True)


def print_training_config() -> None:
    """在训练开始前打印本次实验配置。"""

    print("=" * 70)
    print("开始训练桌面六分类模型")
    print("=" * 70)

    print(f"项目根目录：{PROJECT_ROOT}")
    print(f"预训练模型：{MODEL_PATH}")
    print(f"数据集配置：{DATA_YAML_PATH}")
    print(f"结果目录：{OUTPUT_PROJECT / EXPERIMENT_NAME}")

    print("-" * 70)
    print("训练参数")
    print("-" * 70)

    print(f"实验名称：{EXPERIMENT_NAME}")
    print(f"最大轮数：{EPOCHS}")
    print(f"图片尺寸：{IMAGE_SIZE}")
    print(f"Batch size：{BATCH_SIZE}")
    print(f"训练设备：GPU {DEVICE}")
    print(f"Workers：{WORKERS}")
    print(f"早停轮数：{PATIENCE}")
    print(f"随机种子：{SEED}")

    print("=" * 70)


def main() -> None:
    """训练程序的主函数。"""

    # 第一步：检查所有关键文件。
    check_training_files()

    # 第二步：打印本次训练配置。
    print_training_config()

    # 第三步：加载 YOLO11n 预训练模型。
    #
    # 这里不会立即开始训练，只是把模型加载到程序中。
    model = YOLO(str(MODEL_PATH))

    # 第四步：调用 train() 开始训练。
    #
    # 这些参数与之前命令行中的参数一一对应。
    model.train(
        # 自定义数据集配置文件
        data=str(DATA_YAML_PATH),

        # 最多训练多少轮
        epochs=EPOCHS,

        # 模型输入图片尺寸
        imgsz=IMAGE_SIZE,

        # 每批图片数量
        batch=BATCH_SIZE,

        # 使用哪块 GPU
        device=DEVICE,

        # 数据加载进程数
        workers=WORKERS,

        # 提前停止等待轮数
        patience=PATIENCE,

        # 固定随机种子
        seed=SEED,

        # 所有实验输出的根目录
        project=str(OUTPUT_PROJECT),

        # 当前实验文件夹名称
        name=EXPERIMENT_NAME,

        # 明确指定目标检测任务
        task="detect",

        # 在训练过程中执行验证
        val=True,

        # 输出训练日志
        verbose=True,

        # 不使用内存缓存整个数据集。
        #
        # 当前数据很小，即使开启也可以，
        # 但第一版保持默认、稳妥的磁盘读取方式。
        cache=False,
    )

    # 第五步：训练结束后打印重要文件位置。
    #
    # model.trainer.save_dir 是 Ultralytics 实际使用的
    # 本次训练结果目录。
    save_dir = Path(model.trainer.save_dir)

    print()
    print("=" * 70)
    print("desktop_v2 训练结束")
    print("=" * 70)

    print(f"完整训练结果：{save_dir}")
    print(f"最佳模型权重：{save_dir / 'weights' / 'best.pt'}")
    print(f"最后一轮权重：{save_dir / 'weights' / 'last.pt'}")

    print("=" * 70)


# Windows 使用 workers>0 进行多进程数据加载时，
# 必须保留这个入口保护。
#
# 它可以防止子进程重复执行整个训练脚本。
if __name__ == "__main__":
    main()