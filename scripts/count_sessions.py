"""
统计 complete_images 中每个 session 的图片数量，
以及每个 session 包含的六类目标数量。

运行方法：

    python scripts/count_sessions.py

这个脚本只读取文件，不会移动或修改任何数据。
"""

from collections import defaultdict
from pathlib import Path


# 获取项目根目录：
# D:/hsf/CV/myyolo
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 47 张完整标注图片所在目录
IMAGE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "labelimg_workspace"
    / "complete_images"
)

# 47 张图片对应的完整标签目录
LABEL_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "labelimg_workspace"
    / "complete_labels"
)

# 类别顺序必须与 data.yaml 保持一致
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


def get_session_name(image_stem: str) -> str:
    """
    根据图片文件名提取 session 名称。

    例如图片名：

        session_01_t00001000ms_f00000030.jpg

    去掉扩展名后的 image_stem 是：

        session_01_t00001000ms_f00000030

    我们在 '_t' 前面截断，得到：

        session_01
    """

    if "_t" in image_stem:
        return image_stem.split("_t", maxsplit=1)[0]

    # 如果文件名中没有时间戳，但有帧编号，
    # 就尝试在 '_f' 前面截断。
    if "_f" in image_stem:
        return image_stem.split("_f", maxsplit=1)[0]

    # 如果都没有，就将整个文件名作为一个 session 名称。
    return image_stem


def main() -> None:
    """统计并打印每个 session 的数据分布。"""

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(f"图片目录不存在：{IMAGE_DIR}")

    if not LABEL_DIR.exists():
        raise FileNotFoundError(f"标签目录不存在：{LABEL_DIR}")

    # 找到 complete_images 中的所有图片
    image_paths = sorted(
        path
        for path in IMAGE_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_SUFFIXES
    )

    # session_stats 的数据结构类似：
    #
    # {
    #     "session_01": {
    #         "images": 10,
    #         "classes": [10, 10, 9, 15, 8, 4]
    #     }
    # }
    session_stats = defaultdict(
        lambda: {
            "images": 0,
            "classes": [0] * len(CLASS_NAMES),
        }
    )

    for image_path in image_paths:
        session_name = get_session_name(image_path.stem)

        # 当前 session 的图片数量加 1
        session_stats[session_name]["images"] += 1

        # 找到当前图片对应的同名标签
        label_path = LABEL_DIR / f"{image_path.stem}.txt"

        if not label_path.exists():
            print(f"[警告] 缺少标签：{label_path.name}")
            continue

        lines = label_path.read_text(
            encoding="utf-8"
        ).splitlines()

        for line in lines:
            line = line.strip()

            if not line:
                continue

            parts = line.split()

            if len(parts) != 5:
                print(f"[警告] 标签格式异常：{label_path.name}")
                continue

            try:
                class_id = int(parts[0])
            except ValueError:
                print(f"[警告] 类别编号异常：{label_path.name}")
                continue

            if 0 <= class_id < len(CLASS_NAMES):
                session_stats[session_name]["classes"][class_id] += 1

    print("=" * 105)
    print("完整标注数据的 Session 分布")
    print("=" * 105)

    header = (
        f"{'Session':<22}"
        f"{'图片':>6}"
        f"{'cup':>8}"
        f"{'laptop':>10}"
        f"{'mouse':>8}"
        f"{'charger':>10}"
        f"{'earbuds':>10}"
        f"{'strip':>8}"
    )
    print(header)
    print("-" * 105)

    for session_name in sorted(session_stats):
        stats = session_stats[session_name]
        counts = stats["classes"]

        print(
            f"{session_name:<22}"
            f"{stats['images']:>6}"
            f"{counts[0]:>8}"
            f"{counts[1]:>10}"
            f"{counts[2]:>8}"
            f"{counts[3]:>10}"
            f"{counts[4]:>10}"
            f"{counts[5]:>8}"
        )

    print("-" * 105)
    print(f"Session 数量：{len(session_stats)}")
    print(f"图片总数：{len(image_paths)}")
    print("=" * 105)


if __name__ == "__main__":
    main()