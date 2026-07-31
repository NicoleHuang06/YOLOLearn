"""
使用官方 YOLO11 模型，对待标注图片进行初步标注。

当前只自动标注官方模型能够识别的三个类别：

    cup    -> 自定义类别 0
    laptop -> 自定义类别 1
    mouse  -> 自定义类别 2

下面三个类别不在官方 COCO 数据集中，需要之后使用 LabelImg 手动补充：

    charger
    earbuds_case
    power_strip

脚本不会覆盖已经存在的标签文件，避免破坏人工标注结果。
"""

from pathlib import Path

from ultralytics import YOLO


# ------------------------------------------------------------
# 1. 找到项目根目录
# ------------------------------------------------------------
#
# 当前脚本位于：
# myyolo/scripts/prelabel_seed.py
#
# parents[1] 表示向上返回两层，得到：
# myyolo/
PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------
# 2. 设置模型、图片和标签路径
# ------------------------------------------------------------

# 你已经下载好的官方 YOLO11 模型
MODEL_PATH = PROJECT_ROOT / "models" / "yolo11n.pt"

# 筛选后、准备使用 LabelImg 检查的图片
IMAGE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "labelimg_workspace"
    / "seed_images"
)

# 自动生成的 YOLO 标签保存目录
LABEL_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "labelimg_workspace"
    / "seed_labels"
)


# ------------------------------------------------------------
# 3. 定义自己的六个类别
# ------------------------------------------------------------
#
# 这里的顺序必须和 data.yaml、classes.txt 完全一致。
CUSTOM_CLASSES = [
    "cup",           # 类别编号 0
    "laptop",        # 类别编号 1
    "mouse",         # 类别编号 2
    "charger",       # 类别编号 3
    "earbuds_case",  # 类别编号 4
    "power_strip",   # 类别编号 5
]


# ------------------------------------------------------------
# 4. 把官方 COCO 类别映射到自己的类别编号
# ------------------------------------------------------------
#
# 官方模型检测到 cup 时，不使用它原来的 COCO 编号 41，
# 而是写成我们数据集中的编号 0。
COCO_TO_CUSTOM = {
    "cup": 0,
    "laptop": 1,
    "mouse": 2,
}


# 支持处理的图片格式
IMAGE_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# 置信度阈值。
#
# 0.15 比较低，目的是尽量减少漏框。
# 因为我们之后还会在 LabelImg 中人工删除错误框。
#
# 如果自动生成的错误框太多，可以改成 0.25。
CONFIDENCE = 0.15


def main() -> None:
    """程序主函数。"""

    # 检查模型文件是否存在
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"没有找到模型文件：{MODEL_PATH}"
        )

    # 检查待标注图片目录是否存在
    if not IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"没有找到图片目录：{IMAGE_DIR}"
        )

    # 如果标签目录不存在，就自动创建
    LABEL_DIR.mkdir(parents=True, exist_ok=True)

    # 在标签目录中生成 classes.txt
    #
    # LabelImg 会根据这里的顺序理解类别编号。
    classes_path = LABEL_DIR / "classes.txt"
    classes_path.write_text(
        "\n".join(CUSTOM_CLASSES) + "\n",
        encoding="utf-8",
    )

    # 找到图片目录中的所有图片
    image_paths = sorted(
        path
        for path in IMAGE_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_SUFFIXES
    )

    if not image_paths:
        print(f"没有在以下目录找到图片：{IMAGE_DIR}")
        return

    print("=" * 60)
    print("开始自动预标注")
    print(f"模型：{MODEL_PATH}")
    print(f"图片目录：{IMAGE_DIR}")
    print(f"标签目录：{LABEL_DIR}")
    print(f"图片数量：{len(image_paths)}")
    print(f"置信度阈值：{CONFIDENCE}")
    print("=" * 60)

    # 加载官方 YOLO11 模型
    model = YOLO(str(MODEL_PATH))

    generated_count = 0
    skipped_count = 0

    # 逐张处理图片
    for index, image_path in enumerate(image_paths, start=1):

        # 假设图片名称为：
        # session_01_t00001000ms.jpg
        #
        # 对应标签名称就是：
        # session_01_t00001000ms.txt
        label_path = LABEL_DIR / f"{image_path.stem}.txt"

        # 如果标签已经存在，就跳过。
        #
        # 这样可以防止脚本覆盖你已经在 LabelImg 中
        # 完成人工修改的标签。
        if label_path.exists():
            print(
                f"[{index}/{len(image_paths)}] "
                f"跳过已有标签：{label_path.name}"
            )
            skipped_count += 1
            continue

        # 使用模型预测当前图片
        results = model.predict(
            source=str(image_path),

            # 输入模型的图片尺寸
            imgsz=640,

            # 置信度低于该数值的框会被丢弃
            conf=CONFIDENCE,

            # 使用第 0 块 GPU
            device=0,

            # 不显示大量逐张预测日志
            verbose=False,
        )

        # 当前只有一张输入图片，所以取第一个结果
        result = results[0]

        # 用来保存当前图片的 YOLO 标签内容
        label_lines: list[str] = []

        # result.boxes 保存模型检测到的所有边界框
        if result.boxes is not None:

            # 每个框对应的官方类别编号
            source_class_ids = (
                result.boxes.cls.cpu().tolist()
            )

            # xywhn 表示归一化后的：
            #
            # 中心点 x
            # 中心点 y
            # 框宽度
            # 框高度
            #
            # 它们的取值都在 0 到 1 之间，
            # 正好符合 YOLO 标签格式。
            normalized_boxes = (
                result.boxes.xywhn.cpu().tolist()
            )

            # 同时遍历类别编号和边界框
            for source_class_id, box in zip(
                source_class_ids,
                normalized_boxes,
            ):
                # 根据官方类别编号获取类别名称
                source_class_name = result.names[
                    int(source_class_id)
                ]

                # 只保留 cup、laptop、mouse
                #
                # 其他类别，例如 keyboard、cell phone、
                # potted plant 等，全部忽略。
                if source_class_name not in COCO_TO_CUSTOM:
                    continue

                # 获取映射后的自定义类别编号
                custom_class_id = COCO_TO_CUSTOM[
                    source_class_name
                ]

                # 取出归一化边界框坐标
                x_center, y_center, width, height = box

                # YOLO 检测标签每一行的格式：
                #
                # 类别编号 中心x 中心y 宽度 高度
                label_line = (
                    f"{custom_class_id} "
                    f"{x_center:.6f} "
                    f"{y_center:.6f} "
                    f"{width:.6f} "
                    f"{height:.6f}"
                )

                label_lines.append(label_line)

        # 将当前图片的预测结果写入 txt 文件
        #
        # 即使当前图片没有检测出目标，也会生成一个空的
        # txt 文件。之后仍然需要在 LabelImg 中人工检查。
        label_path.write_text(
            "\n".join(label_lines),
            encoding="utf-8",
        )

        generated_count += 1

        print(
            f"[{index}/{len(image_paths)}] "
            f"{image_path.name}："
            f"生成 {len(label_lines)} 个初始框"
        )

    print("=" * 60)
    print("预标注完成")
    print(f"新生成标签：{generated_count}")
    print(f"跳过已有标签：{skipped_count}")
    print(f"标签保存位置：{LABEL_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()