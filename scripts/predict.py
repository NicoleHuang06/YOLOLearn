"""
Run inference with the trained desktop object detector.

Examples:

    python scripts/predict.py --source datasets/labelimg_workspace/seed_images
    python scripts/predict.py --source datasets/raw_videos/session_01.mp4
    python scripts/predict.py --source 0 --show

The default model is outputs/desktop_v2/weights/best.pt.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from urllib.parse import urlparse

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MODEL_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "desktop_v2"
    / "weights"
    / "best.pt"
)

DEFAULT_OUTPUT_PROJECT = PROJECT_ROOT / "outputs"
DEFAULT_OUTPUT_NAME = "predict"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run YOLO prediction on an image, folder, video, or camera."
    )

    parser.add_argument(
        "--source",
        required=True,
        help=(
            "Input source. Use a file path, folder path, video path, URL, "
            "or camera index such as 0."
        ),
    )
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_PATH),
        help="Model weights path. Defaults to outputs/desktop_v2/weights/best.pt.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold.",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.70,
        help="NMS IoU threshold.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size.",
    )
    parser.add_argument(
        "--device",
        default="0",
        help="Device to use, for example 0 or cpu.",
    )
    parser.add_argument(
        "--project",
        default=str(DEFAULT_OUTPUT_PROJECT),
        help="Output root directory.",
    )
    parser.add_argument(
        "--name",
        default=DEFAULT_OUTPUT_NAME,
        help="Output experiment name under the project directory.",
    )
    parser.add_argument(
        "--save-txt",
        action="store_true",
        help="Save YOLO txt prediction files.",
    )
    parser.add_argument(
        "--save-conf",
        action="store_true",
        help="Save confidence values in txt prediction files.",
    )
    parser.add_argument(
        "--save-crop",
        action="store_true",
        help="Save cropped detections.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display predictions in a window while running.",
    )
    parser.add_argument(
        "--exist-ok",
        action="store_true",
        help="Write into an existing output folder instead of creating predict2, predict3, etc.",
    )

    return parser.parse_args()


def is_url(source: str) -> bool:
    parsed = urlparse(source)
    return parsed.scheme in {"http", "https", "rtsp", "rtmp", "udp"}


def resolve_source(source: str) -> str | int:
    stripped_source = source.strip()

    if stripped_source.isdigit():
        return int(stripped_source)

    if is_url(stripped_source):
        return stripped_source

    source_path = Path(stripped_source)
    if not source_path.is_absolute():
        source_path = PROJECT_ROOT / source_path

    if not source_path.exists():
        raise FileNotFoundError(f"Input source was not found: {source_path}")

    return str(source_path)


def resolve_path(path_value: str, description: str) -> Path:
    path = Path(path_value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.exists():
        raise FileNotFoundError(f"{description} was not found: {path}")

    return path


def print_config(args: argparse.Namespace, model_path: Path, source: str | int) -> None:
    output_project = Path(args.project)
    if not output_project.is_absolute():
        output_project = PROJECT_ROOT / output_project

    print("=" * 70)
    print("YOLO prediction")
    print("=" * 70)
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Model        : {model_path}")
    print(f"Source       : {source}")
    print(f"Output       : {output_project / args.name}")
    print(f"conf / iou   : {args.conf} / {args.iou}")
    print(f"imgsz        : {args.imgsz}")
    print(f"device       : {args.device}")
    print("=" * 70)


def main() -> None:
    args = parse_args()

    model_path = resolve_path(args.model, "Model weights")
    source = resolve_source(args.source)
    output_project = Path(args.project)
    if not output_project.is_absolute():
        output_project = PROJECT_ROOT / output_project
    output_project.mkdir(parents=True, exist_ok=True)

    print_config(args, model_path, source)

    model = YOLO(str(model_path))
    results = model.predict(
        source=source,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        project=str(output_project),
        name=args.name,
        save=True,
        save_txt=args.save_txt,
        save_conf=args.save_conf,
        save_crop=args.save_crop,
        show=args.show,
        exist_ok=args.exist_ok,
        verbose=True,
    )

    save_dir = (
        getattr(results[0], "save_dir", output_project / args.name)
        if results
        else output_project / args.name
    )

    print("=" * 70)
    print("Prediction finished")
    print(f"Saved to: {save_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
