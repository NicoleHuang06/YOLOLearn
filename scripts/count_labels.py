"""
统计 LabelImg 工作区中的图片、标签和各类别实例数量。

运行方法：

    python scripts/count_labels.py

这个脚本不会修改任何文件，只负责检查和统计。
"""

from pathlib import Path


# ------------------------------------------------------------
# 1. 项目目录
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "labelimg_workspace"
    / "complete_images"
)

LABEL_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "labelimg_workspace"
    / "complete_labels"
)


# ------------------------------------------------------------
# 2. 类别名称
# ------------------------------------------------------------

CLASS_NAMES = [
    "cup",
    "laptop",
    "mouse",
    "charger",
    "earbuds_case",
    "power_strip",
]

IMAGE_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


def main() -> None:
    """统计图片、标签和每个类别的框数。"""

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(f"图片目录不存在：{IMAGE_DIR}")

    if not LABEL_DIR.exists():
        raise FileNotFoundError(f"标签目录不存在：{LABEL_DIR}")

    # 找出全部图片
    image_paths = sorted(
        path
        for path in IMAGE_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_SUFFIXES
    )

    # 用字典保存每个类别的框数
    class_counts = {
        class_name: 0
        for class_name in CLASS_NAMES
    }

    labeled_image_count = 0
    missing_label_images = []
    empty_label_images = []
    invalid_lines = []

    for image_path in image_paths:
        # 图片和标签必须拥有相同的主文件名
        #
        # 例如：
        # session_01_001.jpg
        # session_01_001.txt
        label_path = LABEL_DIR / f"{image_path.stem}.txt"

        if not label_path.exists():
            missing_label_images.append(image_path.name)
            continue

        labeled_image_count += 1

        # 读取标签文件中的全部非空行
        lines = [
            line.strip()
            for line in label_path.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]

        # 空标签文件通常表示负样本，即图片中没有目标。
        # 也有可能是还没有完成标注，需要人工确认。
        if not lines:
            empty_label_images.append(image_path.name)
            continue

        for line_number, line in enumerate(lines, start=1):
            parts = line.split()

            # 标准 YOLO 检测标签应当有 5 列：
            #
            # class_id x_center y_center width height
            if len(parts) != 5:
                invalid_lines.append(
                    f"{label_path.name} 第 {line_number} 行："
                    f"列数不是 5"
                )
                continue

            try:
                class_id = int(parts[0])
                coordinates = [
                    float(value)
                    for value in parts[1:]
                ]
            except ValueError:
                invalid_lines.append(
                    f"{label_path.name} 第 {line_number} 行："
                    f"存在无法解析的数字"
                )
                continue

            if class_id < 0 or class_id >= len(CLASS_NAMES):
                invalid_lines.append(
                    f"{label_path.name} 第 {line_number} 行："
                    f"类别编号 {class_id} 不在 0～5 之间"
                )
                continue

            # YOLO 的四个坐标通常都应在 0～1 之间
            if not all(0.0 <= value <= 1.0 for value in coordinates):
                invalid_lines.append(
                    f"{label_path.name} 第 {line_number} 行："
                    f"坐标不在 0～1 之间"
                )
                continue

            class_name = CLASS_NAMES[class_id]
            class_counts[class_name] += 1

    print("=" * 60)
    print("种子数据标注统计")
    print("=" * 60)

    print(f"图片总数：{len(image_paths)}")
    print(f"存在标签文件的图片：{labeled_image_count}")
    print(f"缺少标签文件的图片：{len(missing_label_images)}")
    print(f"空标签文件数量：{len(empty_label_images)}")

    print("\n各类别目标框数量：")

    for class_id, class_name in enumerate(CLASS_NAMES):
        print(
            f"  {class_id}: "
            f"{class_name:<14} "
            f"{class_counts[class_name]} 个"
        )

    if missing_label_images:
        print("\n缺少标签文件的前 10 张图片：")

        for image_name in missing_label_images[:10]:
            print(f"  {image_name}")

    if empty_label_images:
        print("\n空标签文件的前 10 张图片：")

        for image_name in empty_label_images[:10]:
            print(f"  {image_name}")

        print(
            "\n注意：空标签可以表示负样本，"
            "也可能表示图片尚未完成标注，请人工确认。"
        )

    if invalid_lines:
        print("\n发现异常标签：")

        for error in invalid_lines[:20]:
            print(f"  {error}")
    else:
        print("\n没有发现明显的标签格式错误。")

    print("=" * 60)


if __name__ == "__main__":
    main()