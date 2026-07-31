"""
从视频中按固定时间间隔提取图片。

使用示例：

1. 每隔 1 秒提取一张图片：

    python scripts/extract_frames.py --interval 1.0

2. 每隔 2 秒提取一张图片：

    python scripts/extract_frames.py --interval 2.0

3. 指定其他视频目录：

    python scripts/extract_frames.py ^
        --input datasets/raw_videos ^
        --output datasets/extracted_frames ^
        --interval 1.0

默认目录：

    输入视频：
    datasets/raw_videos

    输出图片：
    datasets/extracted_frames

假设输入视频是：

    datasets/raw_videos/session_01.mp4

提取结果会保存在：

    datasets/extracted_frames/session_01/
"""

# 允许在类型注解中使用一些更新、更方便的 Python 写法。
# 对刚开始学习 Python 的你来说，不需要重点理解这一行。
from __future__ import annotations

# argparse 用于读取命令行参数。
# 例如：
# python extract_frames.py --interval 2.0
#
# 这里的 --interval 2.0 就是一个命令行参数。
import argparse

# Path 用于处理文件和文件夹路径。
# 它比直接使用字符串拼接路径更加安全、清晰。
#
# 例如：
# Path("datasets") / "raw_videos"
#
# 最终会自动组成：
# datasets/raw_videos
from pathlib import Path

# OpenCV 是一个常用的计算机视觉库。
# 这里主要使用它读取视频和保存图片。
import cv2


# 定义程序支持的视频文件后缀。
#
# 这里使用集合 set 保存多个后缀。
# 之后程序会检查视频文件的后缀是否在这个集合中。
VIDEO_SUFFIXES = {
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".m4v",
}


def extract_video_frames(
    video_path: Path,
    output_root: Path,
    interval_seconds: float,
) -> int:
    """
    从一个视频中按固定时间间隔提取图片。

    参数：
        video_path:
            要处理的视频文件路径。

            例如：
            datasets/raw_videos/session_01.mp4

        output_root:
            所有图片输出目录的根文件夹。

            例如：
            datasets/extracted_frames

        interval_seconds:
            每隔多少秒保存一张图片。

            例如：
            1.0 表示每隔 1 秒保存一张；
            2.0 表示每隔 2 秒保存一张；
            0.5 表示每隔 0.5 秒保存一张。

    返回值：
        返回成功保存的图片数量。

        例如成功保存了 30 张图片，就返回整数 30。
    """

    # 使用 OpenCV 打开视频。
    #
    # str(video_path) 是把 Path 类型转换为普通字符串，
    # 因为部分 OpenCV 接口更适合接收字符串路径。
    capture = cv2.VideoCapture(str(video_path))

    # isOpened() 用于判断视频是否成功打开。
    #
    # 视频无法打开的常见原因：
    # 1. 视频路径写错；
    # 2. 视频文件损坏；
    # 3. 视频编码格式不被当前 OpenCV 支持；
    # 4. 文件正在被其他程序占用。
    if not capture.isOpened():
        print(f"[失败] 无法打开视频：{video_path}")
        return 0

    # 获取视频帧率 FPS。
    #
    # FPS 表示视频每秒包含多少帧。
    #
    # 例如：
    # fps = 30
    #
    # 表示视频每秒有 30 张画面。
    fps = capture.get(cv2.CAP_PROP_FPS)

    # 获取视频总帧数。
    #
    # OpenCV 返回的值通常是浮点数，
    # 因此使用 int() 转换为整数。
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    # 正常视频的 FPS 应该大于 0。
    #
    # 如果 FPS 小于或等于 0，说明 OpenCV 没有正确读取视频信息。
    if fps <= 0:
        print(f"[失败] 无法读取视频帧率：{video_path}")
        capture.release()
        return 0

    # 计算视频总时长，单位为秒。
    #
    # 计算公式：
    #
    # 视频时长 = 视频总帧数 ÷ 每秒帧数
    #
    # 例如：
    # 总帧数为 900
    # FPS 为 30
    #
    # 视频时长就是：
    # 900 ÷ 30 = 30 秒
    duration_seconds = total_frames / fps

    # 把“每隔多少秒截一张”转换成“每隔多少帧截一张”。
    #
    # 例如：
    # fps = 30
    # interval_seconds = 2
    #
    # frame_interval = 30 × 2 = 60
    #
    # 表示每隔 60 帧保存一张图片。
    #
    # round() 用于四舍五入。
    # max(1, ...) 确保 frame_interval 至少为 1，
    # 防止出现每隔 0 帧保存图片的错误。
    frame_interval = max(1, round(fps * interval_seconds))

    # 为当前视频创建单独的输出文件夹。
    #
    # video_path.stem 表示不带后缀的视频文件名。
    #
    # 例如：
    # video_path 是 session_01.mp4
    # video_path.stem 就是 session_01
    #
    # 因此输出目录会变成：
    # datasets/extracted_frames/session_01
    output_dir = output_root / video_path.stem

    # 创建输出文件夹。
    #
    # parents=True：
    # 如果上级文件夹不存在，也一起创建。
    #
    # exist_ok=True：
    # 如果文件夹已经存在，不报错。
    output_dir.mkdir(parents=True, exist_ok=True)

    # 打印当前视频的信息，方便检查程序是否读取正确。
    print("-" * 60)
    print(f"视频文件：{video_path.name}")
    print(f"视频路径：{video_path}")
    print(f"视频帧率：{fps:.2f} FPS")
    print(f"视频总帧数：{total_frames}")
    print(f"视频时长：{duration_seconds:.2f} 秒")
    print(f"截帧间隔：每 {interval_seconds:.2f} 秒保存一张")
    print(f"对应帧间隔：每 {frame_interval} 帧保存一张")
    print(f"输出目录：{output_dir}")

    # frame_index 表示当前读取到视频的第几帧。
    #
    # 从第 0 帧开始计数。
    frame_index = 0

    # saved_count 用于统计已经成功保存了多少张图片。
    saved_count = 0

    # 使用 while True 循环逐帧读取视频。
    #
    # 当视频读取结束时，会通过 break 退出循环。
    while True:

        # capture.read() 每次读取一帧画面。
        #
        # 它会返回两个结果：
        #
        # success：
        #     是否成功读取当前帧。
        #
        # frame：
        #     当前帧的图片数据。
        success, frame = capture.read()

        # 如果 success 为 False，
        # 说明视频已经读取结束，或者读取过程中发生错误。
        if not success:
            break

        # 判断当前帧是否应该保存。
        #
        # % 是取余运算符。
        #
        # 例如：
        # frame_interval = 30
        #
        # frame_index 为 0、30、60、90 时：
        # frame_index % 30 等于 0
        #
        # 因此这些帧会被保存。
        if frame_index % frame_interval == 0:

            # 计算当前帧位于视频的第几秒。
            #
            # 当前时间 = 当前帧编号 ÷ 视频帧率
            #
            # 例如：
            # frame_index = 60
            # fps = 30
            #
            # timestamp_seconds = 60 ÷ 30 = 2 秒
            timestamp_seconds = frame_index / fps

            # 把秒转换为毫秒。
            #
            # 1 秒 = 1000 毫秒。
            #
            # 使用毫秒放进文件名，可以更准确地区分不同图片。
            timestamp_ms = round(timestamp_seconds * 1000)

            # 生成输出图片的文件名。
            #
            # 假设：
            # 视频名称是 session_01.mp4
            # 当前时间是 2 秒
            # 当前帧编号是 60
            #
            # 最终文件名类似：
            #
            # session_01_t00002000ms_f00000060.jpg
            #
            # t 表示 timestamp，也就是时间戳。
            # f 表示 frame，也就是帧编号。
            #
            # :08d 表示：
            # 把整数补齐为 8 位，不足的位置在左边补 0。
            #
            # 例如：
            # 60 会显示为 00000060
            output_name = (
                f"{video_path.stem}"
                f"_t{timestamp_ms:08d}ms"
                f"_f{frame_index:08d}.jpg"
            )

            # 把输出文件夹和图片文件名拼接起来。
            #
            # 例如：
            # datasets/extracted_frames/session_01/
            # 加上
            # session_01_t00002000ms_f00000060.jpg
            #
            # 得到完整输出路径。
            output_path = output_dir / output_name

            # 使用 OpenCV 保存图片。
            #
            # cv2.imwrite() 返回 True 或 False：
            #
            # True：
            #     保存成功。
            #
            # False：
            #     保存失败。
            #
            # cv2.IMWRITE_JPEG_QUALITY 表示设置 JPG 图片质量。
            # 95 表示较高质量。
            #
            # JPG 质量通常可以设置为 0 到 100：
            # 数值越高，图片越清晰，但文件也越大。
            write_success = cv2.imwrite(
                str(output_path),
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, 95],
            )

            # 根据图片是否保存成功，更新计数或打印警告。
            if write_success:
                saved_count += 1
            else:
                print(f"[警告] 图片保存失败：{output_path}")

        # 当前帧处理完成后，帧编号加 1。
        #
        # 例如：
        # 0 → 1 → 2 → 3……
        frame_index += 1

    # 视频读取完成后释放资源。
    #
    # 这是一个好习惯，可以关闭视频文件并释放占用的内存。
    capture.release()

    # 打印当前视频的处理结果。
    print(f"[完成] {video_path.name} 共提取 {saved_count} 张图片")

    # 把成功保存的图片数量返回给调用者。
    return saved_count


def main() -> None:
    """
    程序主函数。

    主要负责：

    1. 读取命令行参数；
    2. 检查输入目录；
    3. 找到目录中的所有视频；
    4. 依次调用 extract_video_frames() 提取图片；
    5. 打印最终统计结果。
    """

    # 创建命令行参数解析器。
    #
    # description 会显示在：
    #
    # python scripts/extract_frames.py --help
    #
    # 的帮助信息中。
    parser = argparse.ArgumentParser(
        description="按固定时间间隔从视频中提取数据集图片。"
    )

    # 添加 --input 参数。
    #
    # 用于指定原始视频所在目录。
    #
    # type=Path：
    # 把输入的字符串路径自动转换为 Path 对象。
    #
    # default：
    # 当用户没有填写 --input 时，使用默认目录。
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("datasets/raw_videos"),
        help="原始视频目录，默认是 datasets/raw_videos",
    )

    # 添加 --output 参数。
    #
    # 用于指定提取出的图片保存在哪里。
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("datasets/extracted_frames"),
        help="图片输出目录，默认是 datasets/extracted_frames",
    )

    # 添加 --interval 参数。
    #
    # type=float：
    # 允许输入小数，例如 0.5、1.0、1.5。
    #
    # default=1.0：
    # 如果没有填写该参数，默认每隔 1 秒保存一张图片。
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="截帧时间间隔，单位为秒，默认是 1.0",
    )

    # 读取用户输入的命令行参数。
    #
    # 例如执行：
    #
    # python scripts/extract_frames.py --interval 2.0
    #
    # 那么：
    #
    # args.interval 的值就是 2.0
    args = parser.parse_args()

    # 截帧间隔必须大于 0。
    #
    # 0 秒或负数没有实际意义，因此直接抛出错误。
    if args.interval <= 0:
        raise ValueError("--interval 必须大于 0，例如 0.5、1.0 或 2.0。")

    # 检查输入视频目录是否存在。
    #
    # 如果目录不存在，程序直接报错并停止。
    if not args.input.exists():
        raise FileNotFoundError(
            f"输入目录不存在：{args.input}\n"
            "请先创建目录，并把视频放入该目录。"
        )

    # 检查输入路径是否真的是一个文件夹。
    if not args.input.is_dir():
        raise NotADirectoryError(f"输入路径不是文件夹：{args.input}")

    # 查找输入目录中的全部视频文件。
    #
    # args.input.iterdir()：
    # 遍历输入目录中的所有文件和文件夹。
    #
    # path.is_file()：
    # 只保留文件，不保留文件夹。
    #
    # path.suffix：
    # 获取文件后缀，例如 .mp4。
    #
    # path.suffix.lower()：
    # 把后缀转换成小写。
    #
    # 这样 .MP4 和 .mp4 都可以被识别。
    #
    # sorted()：
    # 按文件名排序，保证每次处理顺序一致。
    video_paths = sorted(
        path
        for path in args.input.iterdir()
        if path.is_file()
        and path.suffix.lower() in VIDEO_SUFFIXES
    )

    # 如果没有找到任何支持的视频文件，就打印提示并结束程序。
    if not video_paths:
        print(f"[提示] 没有在以下目录中找到视频：{args.input}")
        print("支持的视频格式：")
        print(", ".join(sorted(VIDEO_SUFFIXES)))
        return

    # 创建总输出目录。
    #
    # 即使目录已经存在，也不会报错。
    args.output.mkdir(parents=True, exist_ok=True)

    # total_saved 用于统计所有视频一共提取了多少张图片。
    total_saved = 0

    # 打印本次任务的基本信息。
    print("=" * 60)
    print("开始从视频中提取图片")
    print(f"输入目录：{args.input}")
    print(f"输出目录：{args.output}")
    print(f"视频数量：{len(video_paths)}")
    print(f"时间间隔：{args.interval} 秒")
    print("=" * 60)

    # 依次处理每一个视频。
    #
    # video_path 每次会代表一个视频文件。
    for video_path in video_paths:

        # 调用前面定义的 extract_video_frames() 函数。
        #
        # 返回值是当前视频成功保存的图片数量。
        saved_count = extract_video_frames(
            video_path=video_path,
            output_root=args.output,
            interval_seconds=args.interval,
        )

        # 把当前视频保存的数量加入总数量。
        total_saved += saved_count

    # 所有视频处理完成后，打印最终统计结果。
    print("=" * 60)
    print("全部视频处理完成")
    print(f"处理视频数量：{len(video_paths)}")
    print(f"共提取图片数量：{total_saved}")
    print(f"图片保存位置：{args.output.resolve()}")
    print("=" * 60)


# Python 文件有两种常见使用方式：
#
# 1. 直接运行：
#
#    python scripts/extract_frames.py
#
# 2. 被其他 Python 文件导入：
#
#    import extract_frames
#
# 只有直接运行这个文件时，下面的条件才成立，
# 程序才会调用 main()。
#
# 这是 Python 程序中非常常见的标准写法。
if __name__ == "__main__":
    main()