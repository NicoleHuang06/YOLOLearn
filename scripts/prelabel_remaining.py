"""
使用 desktop_v1 对尚未完整标注的图片进行预标注。

处理逻辑：

1. seed_images 中共有 127 张图片；
2. complete_images 中有 47 张已经完整标注的图片；
3. 程序根据文件名找出剩余约 80 张图片；
4. 把剩余图片复制到 remaining_images；
5. 使用 desktop_v1/weights/best.pt 预测六个类别；
6. 把预测框保存为标准 YOLO txt 标签；
7. 后续使用 LabelImg 人工检查和修正。

运行方法：

    cd D:\\hsf\\CV\\myyolo
    conda activate yolo
    python scripts\\prelabel_remaining.py
"""

from pathlib import Path
import shutil

from ultralytics import YOLO


# ============================================================
# 1. 项目和文件路径
# ============================================================

# 当前脚本在 myyolo/scripts 下面，
# parents[1] 就是项目根目录 myyolo。
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# V1 训练得到的最佳权重。
MODEL_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "desktop_v1"
    / "weights"
    / "best.pt"
)

# 原始 127 张筛选图片。
SEED_IMAGE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "labelimg_workspace"
    / "seed_images"
)

# 47 张已经完整标注的图片。
COMPLETE_IMAGE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "labelimg_workspace"
    / "complete_images"
)

# 剩余约 80 张图片将复制到这里。
REMAINING_IMAGE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "labelimg_workspace"
    / "remaining_images"
)

# desktop_v1 生成的初始标签保存在这里。
PRELABEL_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "labelimg_workspace"
    / "v1_prelabels"
)


# ============================================================
# 2. 类别顺序
# ============================================================
#
# 必须和 data.yaml、LabelImg classes.txt 完全一致。
CLASS_NAMES = [
    "cup",           # 0
    "laptop",        # 1
    "mouse",         # 2
    "charger",       # 3
    "earbuds_case",  # 4
    "power_strip",   # 5
]


# 支持的图片格式。
IMAGE_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# ============================================================
# 3. 预测参数
# ============================================================

# 预标注更怕漏检，所以先使用较低的置信度阈值。
#
# 如果生成的错误框特别多，可以改成 0.15。
CONFIDENCE = 0.10

# 非极大值抑制使用的 IoU 阈值。
# 用于减少同一个物体出现多个高度重叠的预测框。
IOU_THRESHOLD = 0.50

# 模型输入图片尺寸。
IMAGE_SIZE = 640

# 使用第 0 块显卡。
DEVICE = 0


def check_paths() -> None:
    """检查运行所需的文件和目录是否存在。"""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "没有找到 desktop_v1 的最佳权重：\n"
            f"{MODEL_PATH}"
        )

    if not SEED_IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"没有找到 seed_images：{SEED_IMAGE_DIR}"
        )

    if not COMPLETE_IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"没有找到 complete_images：{COMPLETE_IMAGE_DIR}"
        )

    REMAINING_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    PRELABEL_DIR.mkdir(parents=True, exist_ok=True)


def find_remaining_images() -> list[Path]:
    """
    找出 seed_images 中尚未进入 complete_images 的图片。

    判断依据是文件名。

    例如：

        seed_images 中有 session_01_xxx.jpg

    如果 complete_images 中也有同名图片，
    表示它已经完整标注，不需要再次预标注。

    如果 complete_images 中没有，
    就将它视为剩余图片。
    """

    complete_names = {
        path.name
        for path in COMPLETE_IMAGE_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_SUFFIXES
    }

    remaining_images = [
        path
        for path in SEED_IMAGE_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_SUFFIXES
        and path.name not in complete_names
    ]

    return sorted(remaining_images)


def copy_remaining_images(image_paths: list[Path]) -> None:
    """把剩余图片复制到 remaining_images。"""

    for image_path in image_paths:
        target_path = REMAINING_IMAGE_DIR / image_path.name

        # copy2 会复制文件，并尽量保留原始文件时间等信息。
        shutil.copy2(image_path, target_path)


def save_classes_file() -> None:
    """
    保存 LabelImg 使用的 classes.txt。

    文件中的行号就是类别编号：

        第 1 行 cup           -> 类别 0
        第 2 行 laptop        -> 类别 1
        ...
    """

    classes_path = PRELABEL_DIR / "classes.txt"

    classes_path.write_text(
        "\n".join(CLASS_NAMES) + "\n",
        encoding="utf-8",
    )


def run_prelabel(image_paths: list[Path]) -> None:
    """使用 desktop_v1 逐张生成 YOLO 标签。"""

    # 加载训练好的 desktop_v1。
    model = YOLO(str(MODEL_PATH))

    generated_count = 0
    empty_count = 0
    total_boxes = 0

    for index, source_image_path in enumerate(image_paths, start=1):
        # 使用 remaining_images 中的图片进行预测。
        image_path = REMAINING_IMAGE_DIR / source_image_path.name

        # 每张图片对应一个同名 txt 文件。
        #
        # 例如：
        #
        # session_01_xxx.jpg
        # session_01_xxx.txt
        label_path = PRELABEL_DIR / f"{image_path.stem}.txt"

        # 如果标签已经存在，程序停止，避免覆盖你在 LabelImg
        # 中人工修改过的结果。
        if label_path.exists():
            raise FileExistsError(
                "发现已经存在的预标注标签，为防止覆盖，程序已停止：\n"
                f"{label_path}\n\n"
                "如果这是尚未人工修改的旧结果，请先清空 "
                "v1_prelabels 后重新运行。"
            )

        # 使用 desktop_v1 预测当前图片。
        results = model.predict(
            source=str(image_path),
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            iou=IOU_THRESHOLD,
            device=DEVICE,
            verbose=False,
        )

        # 当前每次只输入一张图片，因此取第一个结果。
        result = results[0]

        # 用于保存当前图片中的所有预测框。
        label_lines: list[str] = []

        if result.boxes is not None:
            # 模型预测的类别编号。
            class_ids = result.boxes.cls.cpu().tolist()

            # 归一化后的 YOLO 边界框：
            #
            # x_center、y_center、width、height
            #
            # 四个数值都在 0～1 之间。
            normalized_boxes = result.boxes.xywhn.cpu().tolist()

            for class_id, box in zip(class_ids, normalized_boxes):
                class_id = int(class_id)

                x_center, y_center, width, height = box

                label_line = (
                    f"{class_id} "
                    f"{x_center:.6f} "
                    f"{y_center:.6f} "
                    f"{width:.6f} "
                    f"{height:.6f}"
                )

                label_lines.append(label_line)

        # 即使没有检测到任何目标，也生成一个空 txt 文件。
        #
        # 后续在 LabelImg 中发现漏检时，可以直接补框。
        label_path.write_text(
            "\n".join(label_lines),
            encoding="utf-8",
        )

        generated_count += 1
        total_boxes += len(label_lines)

        if not label_lines:
            empty_count += 1

        print(
            f"[{index:>3}/{len(image_paths)}] "
            f"{image_path.name}："
            f"{len(label_lines)} 个初始框"
        )

    print()
    print("=" * 70)
    print("desktop_v1 预标注完成")
    print("=" * 70)
    print(f"处理图片：{generated_count}")
    print(f"预测框总数：{total_boxes}")
    print(f"没有预测框的图片：{empty_count}")
    print(f"图片目录：{REMAINING_IMAGE_DIR}")
    print(f"标签目录：{PRELABEL_DIR}")
    print("=" * 70)


def main() -> None:
    """程序主入口。"""

    check_paths()

    remaining_images = find_remaining_images()

    print("=" * 70)
    print("准备使用 desktop_v1 预标注剩余图片")
    print("=" * 70)
    print(f"seed_images 总图片：127")
    print(f"完整标注图片目录：{COMPLETE_IMAGE_DIR}")
    print(f"找到剩余图片：{len(remaining_images)}")
    print(f"模型：{MODEL_PATH}")
    print(f"置信度阈值：{CONFIDENCE}")
    print("=" * 70)

    if not remaining_images:
        print("没有找到需要预标注的剩余图片。")
        return

    copy_remaining_images(remaining_images)
    save_classes_file()
    run_prelabel(remaining_images)


if __name__ == "__main__":
    main()