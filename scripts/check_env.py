import platform
import sys

import torch


def main() -> None:
    print("=" * 60)
    print("视觉模型训练环境检查")
    print("=" * 60)

    print(f"操作系统: {platform.platform()}")
    print(f"Python 版本: {sys.version}")
    print(f"Python 路径: {sys.executable}")
    print(f"PyTorch 版本: {torch.__version__}")

    cuda_available = torch.cuda.is_available()
    print(f"CUDA 是否可用: {cuda_available}")

    if cuda_available:
        print(f"GPU 数量: {torch.cuda.device_count()}")
        print(f"当前 GPU: {torch.cuda.get_device_name(0)}")
        print(f"PyTorch CUDA 版本: {torch.version.cuda}")

        properties = torch.cuda.get_device_properties(0)
        gpu_memory_gb = properties.total_memory / 1024**3
        print(f"显存大小: {gpu_memory_gb:.2f} GB")

        test_tensor = torch.rand(3, 3, device="cuda")
        print(f"GPU 张量测试成功:\n{test_tensor}")
    else:
        print("警告：PyTorch 当前无法使用 NVIDIA GPU。")
        print("模型仍可在 CPU 上运行，但训练速度会非常慢。")

    print("=" * 60)


if __name__ == "__main__":
    main()