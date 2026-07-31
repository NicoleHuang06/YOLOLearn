"""
构建当前最新版桌面物体检测数据集。

数据由两部分组成：

第一部分：
    complete_images
    complete_labels

    这是最初人工完整标注的 47 张图片。

第二部分：
    remaining_images
    v1_prelabels

    这是 desktop_v1 预标注后，又经过人工完整修正的图片。

程序会把两部分数据合并，并按照 session 划分：

训练集 train：
    session_01
    session_02
    session_04

验证集 val：
    session_03
    session_05
    session_06

最终生成：

datasets/my_dataset/
├─ images/
│  ├─ train/
│  └─ val/
├─ labels/
│  ├─ train/
│  └─ val/
├─ dataset_manifest.csv
└─ dataset_summary.json

同时自动更新：

configs/data.yaml

运行方法：

    cd D:\\hsf\\CV\\myyolo
    conda activate yolo
    python scripts\\build_dataset.py

注意：

1. 本脚本会清空并重建 my_dataset 中的 train 和 val。
2. 不会删除 labelimg_workspace 中的原始图片和标签。
3. 不会删除 outputs/desktop_v1。
4. 不会处理或删除未来可能存在的 test 数据集。
"""

from __future__ import annotations

# csv 用于生成数据清单 dataset_manifest.csv。
import csv

# json 用于生成数据统计 dataset_summary.json。
import json

# shutil 用于复制文件、删除和重建文件夹。
import shutil

# Counter 用于统计每个类别出现了多少个目标框。
from collections import Counter

# Path 用于安全、清晰地处理 Windows 文件路径。
from pathlib import Path


# ============================================================
# 1. 项目根目录
# ============================================================

# 当前脚本位置是：
#
# D:/hsf/CV/myyolo/scripts/build_dataset.py
#
# parents[0] 是 scripts 文件夹。
# parents[1] 是项目根目录 myyolo。
PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ============================================================
# 2. 两部分完整标注数据的位置
# ============================================================

# 第一部分：最初人工完整标注的图片。
COMPLETE_IMAGE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "labelimg_workspace"
    / "complete_images"
)

# 第一部分对应的完整标签。
COMPLETE_LABEL_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "labelimg_workspace"
    / "complete_labels"
)


# 第二部分：desktop_v1 预标注后人工修正的图片。
REMAINING_IMAGE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "labelimg_workspace"
    / "remaining_images"
)

# 第二部分人工修正后的标签。
#
# 虽然文件夹仍然叫 v1_prelabels，
# 但现在里面保存的已经是人工检查后的正确标签。
CORRECTED_LABEL_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "labelimg_workspace"
    / "v1_prelabels"
)


# ============================================================
# 3. 最终正式数据集目录
# ============================================================

# 当前最新版数据集统一放在 my_dataset 中。
DATASET_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "my_dataset"
)

TRAIN_IMAGE_DIR = DATASET_ROOT / "images" / "train"
VAL_IMAGE_DIR = DATASET_ROOT / "images" / "val"

TRAIN_LABEL_DIR = DATASET_ROOT / "labels" / "train"
VAL_LABEL_DIR = DATASET_ROOT / "labels" / "val"


# 数据集配置文件。
DATA_YAML_PATH = PROJECT_ROOT / "configs" / "data.yaml"

# 数据清单。
MANIFEST_PATH = DATASET_ROOT / "dataset_manifest.csv"

# 数据统计结果。
SUMMARY_PATH = DATASET_ROOT / "dataset_summary.json"


# ============================================================
# 4. 数据划分规则
# ============================================================

# 这些 session 中的全部图片都放入训练集。
TRAIN_SESSIONS = {
    "session_01",
    "session_02",
    "session_04",    
    "session_03",
}

# 这些 session 中的全部图片都放入验证集。
VAL_SESSIONS = {
    "session_05",
    "session_06",
}


# ============================================================
# 5. 类别定义
# ============================================================

# 类别顺序必须始终和 LabelImg 中的 classes.txt 一致。
#
# 列表下标就是 YOLO 类别编号：
#
# CLASS_NAMES[0] 是 cup
# CLASS_NAMES[1] 是 laptop
# ...
CLASS_NAMES = [
    "cup",           # 0：水杯
    "laptop",        # 1：笔记本电脑
    "mouse",         # 2：鼠标
    "charger",       # 3：充电器或电源适配器主体
    "earbuds_case",  # 4：蓝牙耳机充电盒
    "power_strip",   # 5：插线板主体
]


# 程序支持识别的图片后缀。
IMAGE_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# 你当前预计应该一共有 127 张图片。
#
# 如果以后扩充数据，可以修改这个数字。
# 如果不想检查总数，也可以改成 None。
EXPECTED_TOTAL_IMAGES: int | None = 127


# ============================================================
# 6. 获取 session 名称
# ============================================================

def get_session_name(image_stem: str) -> str:
    """
    从图片名称中提取 session 名称。

    image_stem 是去掉图片后缀后的文件名。

    例如原文件：

        session_01_t00001000ms_f00000030.jpg

    image_stem 是：

        session_01_t00001000ms_f00000030

    在 "_t" 前面截断之后得到：

        session_01

    参数：
        image_stem:
            不包含文件扩展名的图片名称。

    返回：
        提取出的 session 名称。
    """

    # 截帧脚本生成的文件通常包含 "_t" 时间戳。
    if "_t" in image_stem:
        return image_stem.split("_t", maxsplit=1)[0]

    # 如果没有 "_t"，但包含 "_f" 帧编号，
    # 就尝试在 "_f" 前截断。
    if "_f" in image_stem:
        return image_stem.split("_f", maxsplit=1)[0]

    # 如果文件名不符合上面两种格式，
    # 就把完整文件名视为 session 名称。
    return image_stem


# ============================================================
# 7. 查找图片
# ============================================================

def find_images(image_dir: Path) -> list[Path]:
    """
    查找一个目录下的全部图片文件。

    这里只查找当前文件夹中的图片，
    不会递归进入更深层的子文件夹。

    参数：
        image_dir:
            要扫描的图片文件夹。

    返回：
        按文件名排序后的图片路径列表。
    """

    if not image_dir.exists():
        raise FileNotFoundError(
            "没有找到图片目录：\n"
            f"{image_dir}"
        )

    if not image_dir.is_dir():
        raise NotADirectoryError(
            f"该路径不是文件夹：{image_dir}"
        )

    image_paths = sorted(
        path
        for path in image_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_SUFFIXES
    )

    return image_paths


# ============================================================
# 8. 检查 YOLO 标签
# ============================================================

def validate_label(label_path: Path) -> tuple[Counter, int]:
    """
    检查一份 YOLO 检测标签是否有效。

    YOLO 每一行的标准格式是：

        class_id x_center y_center width height

    例如：

        1 0.512500 0.483333 0.600000 0.700000

    五列分别表示：

        class_id：
            类别编号，例如 laptop 是 1。

        x_center：
            边界框中心点的横坐标。

        y_center：
            边界框中心点的纵坐标。

        width：
            边界框宽度。

        height：
            边界框高度。

    后四个数都已经除以图片宽度或高度，
    因此正常取值范围是 0～1。

    参数：
        label_path:
            要检查的 txt 标签文件。

    返回：
        class_counts：
            当前标签中各类别目标框的数量。

        box_count：
            当前标签文件中的目标框总数。
    """

    if not label_path.exists():
        raise FileNotFoundError(
            "图片缺少对应标签：\n"
            f"{label_path}"
        )

    if not label_path.is_file():
        raise FileNotFoundError(
            f"标签路径不是文件：{label_path}"
        )

    # Counter 会记录每个类别编号出现了多少次。
    class_counts: Counter = Counter()

    # 读取标签文件的所有行。
    lines = label_path.read_text(
        encoding="utf-8"
    ).splitlines()

    box_count = 0

    for line_number, original_line in enumerate(lines, start=1):
        # 去掉一行开头和结尾的空格。
        line = original_line.strip()

        # 跳过空行。
        if not line:
            continue

        # 按空格拆分。
        parts = line.split()

        # YOLO 检测标签必须正好有五列。
        if len(parts) != 5:
            raise ValueError(
                f"标签格式错误：{label_path}\n"
                f"第 {line_number} 行应当有 5 列，"
                f"实际有 {len(parts)} 列：\n"
                f"{original_line}"
            )

        try:
            # 第一列必须是整数类别编号。
            class_id = int(parts[0])

            # 后四列必须能转换为小数。
            x_center = float(parts[1])
            y_center = float(parts[2])
            width = float(parts[3])
            height = float(parts[4])

        except ValueError as error:
            raise ValueError(
                f"标签存在无法解析的数字：{label_path}\n"
                f"第 {line_number} 行：\n"
                f"{original_line}"
            ) from error

        # 当前只有 6 类，因此类别编号只能是 0～5。
        if not 0 <= class_id < len(CLASS_NAMES):
            raise ValueError(
                f"类别编号错误：{label_path}\n"
                f"第 {line_number} 行的类别编号是 {class_id}，"
                f"允许范围是 0～{len(CLASS_NAMES) - 1}。"
            )

        # 中心坐标应该在 0～1 之间。
        if not 0.0 <= x_center <= 1.0:
            raise ValueError(
                f"x_center 超出 0～1：{label_path}\n"
                f"第 {line_number} 行：{x_center}"
            )

        if not 0.0 <= y_center <= 1.0:
            raise ValueError(
                f"y_center 超出 0～1：{label_path}\n"
                f"第 {line_number} 行：{y_center}"
            )

        # 宽度和高度必须大于 0，并且不能超过 1。
        if not 0.0 < width <= 1.0:
            raise ValueError(
                f"width 不合法：{label_path}\n"
                f"第 {line_number} 行：{width}"
            )

        if not 0.0 < height <= 1.0:
            raise ValueError(
                f"height 不合法：{label_path}\n"
                f"第 {line_number} 行：{height}"
            )

        # 检查边界框是否基本位于图片范围内。
        #
        # 左边界 = 中心 x - 宽度 / 2
        # 右边界 = 中心 x + 宽度 / 2
        # 上边界 = 中心 y - 高度 / 2
        # 下边界 = 中心 y + 高度 / 2
        left = x_center - width / 2
        right = x_center + width / 2
        top = y_center - height / 2
        bottom = y_center + height / 2

        # 由于保存小数时可能存在极小的舍入误差，
        # 这里允许 0.000001 的误差。
        tolerance = 1e-6

        if (
            left < -tolerance
            or top < -tolerance
            or right > 1.0 + tolerance
            or bottom > 1.0 + tolerance
        ):
            raise ValueError(
                f"边界框超出图片范围：{label_path}\n"
                f"第 {line_number} 行：{original_line}\n"
                f"计算边界：left={left:.6f}, "
                f"top={top:.6f}, "
                f"right={right:.6f}, "
                f"bottom={bottom:.6f}"
            )

        # 当前类别实例数加 1。
        class_counts[class_id] += 1

        # 当前图片的目标框总数加 1。
        box_count += 1

    # 空标签文件在 YOLO 中可以代表负样本。
    #
    # 你当前的数据据说每张图片都有目标，因此这里只给出警告，
    # 不直接阻止数据集构建。
    if box_count == 0:
        print(f"[警告] 空标签文件：{label_path.name}")

    return class_counts, box_count


# ============================================================
# 9. 收集两部分数据
# ============================================================

def collect_source_samples() -> list[dict]:
    """
    收集两部分完整数据，并建立统一的样本列表。

    每个样本都会保存：

        image_path：
            图片文件路径。

        label_path：
            标签文件路径。

        source：
            数据来自 complete 还是 corrected。

    返回：
        包含全部样本信息的列表。
    """

    # 查找第一部分的 47 张完整图片。
    complete_images = find_images(COMPLETE_IMAGE_DIR)

    # 查找第二部分人工修正完成的图片。
    corrected_images = find_images(REMAINING_IMAGE_DIR)

    print("=" * 75)
    print("读取完整标注数据")
    print("=" * 75)
    print(f"原人工完整标注图片：{len(complete_images)}")
    print(f"V1 预标注后修正图片：{len(corrected_images)}")

    # 保存已经见过的文件名，防止两组图片重名。
    seen_image_names: set[str] = set()

    samples: list[dict] = []

    # 处理第一部分数据。
    for image_path in complete_images:
        if image_path.name in seen_image_names:
            raise RuntimeError(
                f"发现重复图片文件名：{image_path.name}"
            )

        seen_image_names.add(image_path.name)

        label_path = (
            COMPLETE_LABEL_DIR
            / f"{image_path.stem}.txt"
        )

        samples.append(
            {
                "image_path": image_path,
                "label_path": label_path,
                "source": "complete",
            }
        )

    # 处理第二部分数据。
    for image_path in corrected_images:
        if image_path.name in seen_image_names:
            raise RuntimeError(
                "同一张图片同时出现在 complete_images "
                "和 remaining_images 中：\n"
                f"{image_path.name}"
            )

        seen_image_names.add(image_path.name)

        label_path = (
            CORRECTED_LABEL_DIR
            / f"{image_path.stem}.txt"
        )

        samples.append(
            {
                "image_path": image_path,
                "label_path": label_path,
                "source": "v1_corrected",
            }
        )

    # 按图片名称排序，保证每次运行顺序一致。
    samples.sort(
        key=lambda sample: sample["image_path"].name
    )

    print(f"合并后图片总数：{len(samples)}")
    print("=" * 75)

    # 检查是否符合预期的 127 张。
    if (
        EXPECTED_TOTAL_IMAGES is not None
        and len(samples) != EXPECTED_TOTAL_IMAGES
    ):
        raise RuntimeError(
            "合并后的图片数量不符合预期。\n"
            f"预期：{EXPECTED_TOTAL_IMAGES}\n"
            f"实际：{len(samples)}\n\n"
            "请检查 complete_images 和 remaining_images "
            "是否存在遗漏或重复。"
        )

    return samples


# ============================================================
# 10. 清理并创建正式数据集目录
# ============================================================

def rebuild_output_directories() -> None:
    """
    清理并重新创建 my_dataset 的 train 和 val 文件夹。

    只会处理以下四个目录：

        my_dataset/images/train
        my_dataset/images/val
        my_dataset/labels/train
        my_dataset/labels/val

    不会删除：

        labelimg_workspace
        outputs
        models
        scripts
        my_dataset/images/test
        my_dataset/labels/test
    """

    # 安全检查，防止因为路径配置错误而误删其他位置。
    expected_dataset_root = (
        PROJECT_ROOT
        / "datasets"
        / "my_dataset"
    ).resolve()

    if DATASET_ROOT.resolve() != expected_dataset_root:
        raise RuntimeError(
            "DATASET_ROOT 路径不符合预期，"
            "为防止误删文件，程序停止。"
        )

    directories_to_rebuild = [
        TRAIN_IMAGE_DIR,
        VAL_IMAGE_DIR,
        TRAIN_LABEL_DIR,
        VAL_LABEL_DIR,
    ]

    print("准备重建以下目录：")

    for directory in directories_to_rebuild:
        print(f"  {directory}")

        # 如果目录已经存在，连同其中旧文件一起删除。
        if directory.exists():
            shutil.rmtree(directory)

        # 重新创建空目录。
        directory.mkdir(parents=True, exist_ok=True)

    # 确保 my_dataset 根目录存在。
    DATASET_ROOT.mkdir(parents=True, exist_ok=True)


# ============================================================
# 11. 根据 session 判断 train 或 val
# ============================================================

def determine_split(session_name: str) -> str:
    """
    根据 session 名称判断图片应该进入 train 还是 val。

    返回：
        "train" 或 "val"
    """

    if session_name in TRAIN_SESSIONS:
        return "train"

    if session_name in VAL_SESSIONS:
        return "val"

    # 如果出现没有配置的 session，不要偷偷跳过，
    # 而是直接报错，提醒我们明确处理。
    raise ValueError(
        f"发现未配置的数据 session：{session_name}\n"
        f"训练集 session：{sorted(TRAIN_SESSIONS)}\n"
        f"验证集 session：{sorted(VAL_SESSIONS)}"
    )


# ============================================================
# 12. 写入 data.yaml
# ============================================================

def write_data_yaml() -> None:
    """
    自动生成 Ultralytics YOLO 使用的 data.yaml。

    Windows 路径在 YAML 中使用正斜杠 /，
    可以避免反斜杠转义问题。
    """

    DATA_YAML_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # as_posix() 会把 Windows 反斜杠转换成正斜杠。
    dataset_path = DATASET_ROOT.resolve().as_posix()

    yaml_content = (
        f"path: {dataset_path}\n"
        "\n"
        "train: images/train\n"
        "val: images/val\n"
        "\n"
        "names:\n"
        "  0: cup\n"
        "  1: laptop\n"
        "  2: mouse\n"
        "  3: charger\n"
        "  4: earbuds_case\n"
        "  5: power_strip\n"
    )

    DATA_YAML_PATH.write_text(
        yaml_content,
        encoding="utf-8",
    )


# ============================================================
# 13. 构建正式数据集
# ============================================================

def build_dataset(samples: list[dict]) -> None:
    """
    检查全部标签，并把图片和标签复制到正式数据集。

    参数：
        samples:
            collect_source_samples() 返回的样本列表。
    """

    # 统计 train 和 val 各有多少张图片。
    split_image_counts: Counter = Counter()

    # 统计 train 和 val 各有多少个目标框。
    split_box_counts: Counter = Counter()

    # 分别统计 train 和 val 中每个类别的实例数。
    split_class_counts = {
        "train": Counter(),
        "val": Counter(),
    }

    # 统计每个 session 的图片数。
    session_image_counts: Counter = Counter()

    # dataset_manifest.csv 中的每一行。
    manifest_rows: list[dict] = []

    for index, sample in enumerate(samples, start=1):
        image_path: Path = sample["image_path"]
        label_path: Path = sample["label_path"]
        source: str = sample["source"]

        # 从图片名称中提取 session。
        session_name = get_session_name(image_path.stem)

        # 根据 session 决定进入 train 或 val。
        split_name = determine_split(session_name)

        # 检查当前标签格式，并得到类别数量。
        class_counts, box_count = validate_label(label_path)

        # 选择目标目录。
        if split_name == "train":
            target_image_dir = TRAIN_IMAGE_DIR
            target_label_dir = TRAIN_LABEL_DIR
        else:
            target_image_dir = VAL_IMAGE_DIR
            target_label_dir = VAL_LABEL_DIR

        target_image_path = target_image_dir / image_path.name
        target_label_path = target_label_dir / label_path.name

        # 复制图片。
        shutil.copy2(
            image_path,
            target_image_path,
        )

        # 复制同名标签。
        shutil.copy2(
            label_path,
            target_label_path,
        )

        # 更新统计。
        split_image_counts[split_name] += 1
        split_box_counts[split_name] += box_count
        split_class_counts[split_name].update(class_counts)
        session_image_counts[session_name] += 1

        # 将当前图片记录到数据清单中。
        manifest_rows.append(
            {
                "filename": image_path.name,
                "session": session_name,
                "split": split_name,
                "source": source,
                "box_count": box_count,
                "image_path": str(target_image_path),
                "label_path": str(target_label_path),
            }
        )

        print(
            f"[{index:>3}/{len(samples)}] "
            f"{split_name:<5} | "
            f"{session_name:<12} | "
            f"{image_path.name} | "
            f"{box_count} 个框"
        )

    # --------------------------------------------------------
    # 检查复制后的图片和标签数量是否一致
    # --------------------------------------------------------

    actual_train_images = len(
        [
            path
            for path in TRAIN_IMAGE_DIR.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_SUFFIXES
        ]
    )

    actual_train_labels = len(
        list(TRAIN_LABEL_DIR.glob("*.txt"))
    )

    actual_val_images = len(
        [
            path
            for path in VAL_IMAGE_DIR.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_SUFFIXES
        ]
    )

    actual_val_labels = len(
        list(VAL_LABEL_DIR.glob("*.txt"))
    )

    if actual_train_images != actual_train_labels:
        raise RuntimeError(
            "训练集图片与标签数量不一致：\n"
            f"图片：{actual_train_images}\n"
            f"标签：{actual_train_labels}"
        )

    if actual_val_images != actual_val_labels:
        raise RuntimeError(
            "验证集图片与标签数量不一致：\n"
            f"图片：{actual_val_images}\n"
            f"标签：{actual_val_labels}"
        )

    if (
        actual_train_images + actual_val_images
        != len(samples)
    ):
        raise RuntimeError(
            "最终数据集图片总数与源数据不一致。"
        )

    # --------------------------------------------------------
    # 检查 train 和 val 是否都包含六个类别
    # --------------------------------------------------------

    for split_name in ("train", "val"):
        missing_classes = [
            CLASS_NAMES[class_id]
            for class_id in range(len(CLASS_NAMES))
            if split_class_counts[split_name][class_id] == 0
        ]

        if missing_classes:
            raise RuntimeError(
                f"{split_name} 中缺少以下类别："
                f"{missing_classes}"
            )

    # 生成 CSV 数据清单。
    write_manifest(manifest_rows)

    # 生成 JSON 数据统计。
    write_summary(
        total_images=len(samples),
        split_image_counts=split_image_counts,
        split_box_counts=split_box_counts,
        split_class_counts=split_class_counts,
        session_image_counts=session_image_counts,
    )

    # 自动生成 data.yaml。
    write_data_yaml()

    # 打印最终统计结果。
    print_final_summary(
        total_images=len(samples),
        split_image_counts=split_image_counts,
        split_box_counts=split_box_counts,
        split_class_counts=split_class_counts,
        session_image_counts=session_image_counts,
    )


# ============================================================
# 14. 生成 CSV 数据清单
# ============================================================

def write_manifest(manifest_rows: list[dict]) -> None:
    """
    生成 dataset_manifest.csv。

    它可以记录每张图片：

        来自哪个 session；
        被分入 train 还是 val；
        来自原人工标注还是 V1 修正数据；
        一共有多少个目标框。
    """

    fieldnames = [
        "filename",
        "session",
        "split",
        "source",
        "box_count",
        "image_path",
        "label_path",
    ]

    with MANIFEST_PATH.open(
        mode="w",
        encoding="utf-8-sig",
        newline="",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(manifest_rows)


# ============================================================
# 15. 生成 JSON 数据统计
# ============================================================

def write_summary(
    total_images: int,
    split_image_counts: Counter,
    split_box_counts: Counter,
    split_class_counts: dict[str, Counter],
    session_image_counts: Counter,
) -> None:
    """生成 dataset_summary.json。"""

    summary = {
        "total_images": total_images,
        "splits": {
            split_name: {
                "images": split_image_counts[split_name],
                "boxes": split_box_counts[split_name],
                "classes": {
                    CLASS_NAMES[class_id]:
                        split_class_counts[split_name][class_id]
                    for class_id in range(len(CLASS_NAMES))
                },
            }
            for split_name in ("train", "val")
        },
        "sessions": dict(
            sorted(session_image_counts.items())
        ),
        "class_names": {
            str(class_id): class_name
            for class_id, class_name in enumerate(CLASS_NAMES)
        },
        "train_sessions": sorted(TRAIN_SESSIONS),
        "val_sessions": sorted(VAL_SESSIONS),
    }

    SUMMARY_PATH.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


# ============================================================
# 16. 打印最终统计
# ============================================================

def print_final_summary(
    total_images: int,
    split_image_counts: Counter,
    split_box_counts: Counter,
    split_class_counts: dict[str, Counter],
    session_image_counts: Counter,
) -> None:
    """在终端中打印构建结果。"""

    print()
    print("=" * 80)
    print("桌面目标检测数据集构建完成")
    print("=" * 80)

    print(f"图片总数：{total_images}")
    print(
        f"训练集：{split_image_counts['train']} 张图片，"
        f"{split_box_counts['train']} 个目标框"
    )
    print(
        f"验证集：{split_image_counts['val']} 张图片，"
        f"{split_box_counts['val']} 个目标框"
    )

    print()
    print("各 Session 图片数量：")

    for session_name in sorted(session_image_counts):
        split_name = determine_split(session_name)

        print(
            f"  {session_name:<12}"
            f"{session_image_counts[session_name]:>4} 张"
            f"  → {split_name}"
        )

    print()
    print("各类别目标框数量：")

    header = (
        f"{'类别':<18}"
        f"{'train':>10}"
        f"{'val':>10}"
        f"{'total':>10}"
    )

    print(header)
    print("-" * 48)

    for class_id, class_name in enumerate(CLASS_NAMES):
        train_count = split_class_counts["train"][class_id]
        val_count = split_class_counts["val"][class_id]
        total_count = train_count + val_count

        print(
            f"{class_name:<18}"
            f"{train_count:>10}"
            f"{val_count:>10}"
            f"{total_count:>10}"
        )

    print("-" * 48)
    print(f"正式数据集：{DATASET_ROOT}")
    print(f"数据集配置：{DATA_YAML_PATH}")
    print(f"数据清单：{MANIFEST_PATH}")
    print(f"统计文件：{SUMMARY_PATH}")
    print("=" * 80)


# ============================================================
# 17. 程序主入口
# ============================================================

def main() -> None:
    """程序主函数。"""

    print("=" * 80)
    print("开始构建最新版 my_dataset")
    print("=" * 80)

    print("数据来源：")
    print(f"  完整图片：{COMPLETE_IMAGE_DIR}")
    print(f"  完整标签：{COMPLETE_LABEL_DIR}")
    print(f"  修正图片：{REMAINING_IMAGE_DIR}")
    print(f"  修正标签：{CORRECTED_LABEL_DIR}")

    print()
    print("划分规则：")
    print(f"  train：{sorted(TRAIN_SESSIONS)}")
    print(f"  val：  {sorted(VAL_SESSIONS)}")
    print("=" * 80)

    # 1. 收集完整的 127 张数据。
    samples = collect_source_samples()

    # 2. 清理并重建 my_dataset 中的 train 和 val。
    rebuild_output_directories()

    # 3. 检查标签、复制文件、生成统计结果。
    build_dataset(samples)


# Windows 标准程序入口。
if __name__ == "__main__":
    main()