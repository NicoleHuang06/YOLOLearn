"""
把 complete_images 和 complete_labels 中的完整标注数据，
按照 session 划分到 YOLO 正式数据集的 train 和 val 中。

当前划分：

训练集：
    session_01
    session_02
    session_04

验证集：
    session_03
    session_05
    session_06

运行方法：

    python scripts/split_dataset.py

注意：
1. 程序使用“复制”，不会删除 complete 文件夹中的原始数据。
2. 为了避免混入旧数据，目标 train 和 val 文件夹必须为空。
"""

from pathlib import Path
import shutil


# 项目根目录：D:/hsf/CV/myyolo
PROJECT_ROOT = Path(__file__).resolve().parents[1]


# 完整标注数据所在位置
SOURCE_IMAGE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "labelimg_workspace"
    / "complete_images"
)

SOURCE_LABEL_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "labelimg_workspace"
    / "complete_labels"
)


# 最终 YOLO 数据集目录
DATASET_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "my_dataset"
)


# 指定哪些 session 放入训练集
TRAIN_SESSIONS = {
    "session_01",
    "session_02",
    "session_04",
}


# 指定哪些 session 放入验证集
VAL_SESSIONS = {
    "session_03",
    "session_05",
    "session_06",
}


# 支持的图片格式
IMAGE_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


def get_session_name(image_stem: str) -> str:
    """
    从图片名称中提取 session 名称。

    例如：

        session_01_t00001000ms_f00000030

    会得到：

        session_01
    """

    if "_t" in image_stem:
        return image_stem.split("_t", maxsplit=1)[0]

    if "_f" in image_stem:
        return image_stem.split("_f", maxsplit=1)[0]

    return image_stem


def check_directory_is_empty(directory: Path) -> None:
    """
    检查目标文件夹是否为空。

    如果文件夹中已经存在文件，程序停止运行，
    防止把本次数据和之前的数据混在一起。
    """

    directory.mkdir(parents=True, exist_ok=True)

    existing_files = [
        path
        for path in directory.iterdir()
        if path.is_file()
    ]

    if existing_files:
        raise RuntimeError(
            f"目标目录不是空的：{directory}\n"
            "请先确认并清理旧数据，然后重新运行脚本。"
        )


def main() -> None:
    """程序主函数。"""

    if not SOURCE_IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"完整图片目录不存在：{SOURCE_IMAGE_DIR}"
        )

    if not SOURCE_LABEL_DIR.exists():
        raise FileNotFoundError(
            f"完整标签目录不存在：{SOURCE_LABEL_DIR}"
        )

    # 建立四个目标文件夹
    train_image_dir = DATASET_ROOT / "images" / "train"
    val_image_dir = DATASET_ROOT / "images" / "val"
    train_label_dir = DATASET_ROOT / "labels" / "train"
    val_label_dir = DATASET_ROOT / "labels" / "val"

    target_directories = [
        train_image_dir,
        val_image_dir,
        train_label_dir,
        val_label_dir,
    ]

    # 确保目标文件夹为空
    for directory in target_directories:
        check_directory_is_empty(directory)

    # 找出所有完整标注图片
    image_paths = sorted(
        path
        for path in SOURCE_IMAGE_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_SUFFIXES
    )

    train_count = 0
    val_count = 0
    skipped_count = 0

    for image_path in image_paths:
        session_name = get_session_name(image_path.stem)

        # 找到图片对应的同名标签文件
        label_path = (
            SOURCE_LABEL_DIR
            / f"{image_path.stem}.txt"
        )

        if not label_path.exists():
            raise FileNotFoundError(
                f"图片缺少对应标签：\n"
                f"图片：{image_path.name}\n"
                f"标签应为：{label_path.name}"
            )

        if session_name in TRAIN_SESSIONS:
            target_image_dir = train_image_dir
            target_label_dir = train_label_dir
            train_count += 1

        elif session_name in VAL_SESSIONS:
            target_image_dir = val_image_dir
            target_label_dir = val_label_dir
            val_count += 1

        else:
            print(
                f"[跳过] 未配置的数据："
                f"{image_path.name}，session={session_name}"
            )
            skipped_count += 1
            continue

        # 复制图片
        shutil.copy2(
            image_path,
            target_image_dir / image_path.name,
        )

        # 复制对应标签
        shutil.copy2(
            label_path,
            target_label_dir / label_path.name,
        )

    print("=" * 60)
    print("数据集划分完成")
    print("=" * 60)
    print(f"训练集图片：{train_count}")
    print(f"验证集图片：{val_count}")
    print(f"跳过图片：{skipped_count}")
    print()
    print(f"训练图片：{train_image_dir}")
    print(f"训练标签：{train_label_dir}")
    print(f"验证图片：{val_image_dir}")
    print(f"验证标签：{val_label_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()