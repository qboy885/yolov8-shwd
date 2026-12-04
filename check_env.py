import argparse
import sys

from common import check_device


def main() -> None:
    parser = argparse.ArgumentParser(description="检查项目依赖和设备，运行少量张量及 NMS 运算。")
    parser.add_argument("--device", default="0", help="显卡编号，或 cpu。")
    args = parser.parse_args()

    import cv2
    import torch
    import torchvision
    import ultralytics

    print(f"Python         {sys.version.split()[0]} ({sys.executable})")
    print(f"PyTorch        {torch.__version__}")
    print(f"PyTorch CUDA   {torch.version.cuda}")
    print(f"torchvision    {torchvision.__version__}")
    print(f"Ultralytics    {ultralytics.__version__}")
    print(f"OpenCV         {cv2.__version__}")
    print(f"CUDA 可用      {torch.cuda.is_available()}")
    check_device(args.device)
    device = torch.device("cpu" if args.device == "cpu" else f"cuda:{args.device}")
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        print(f"GPU            {properties.name} ({properties.total_memory / 1024**3:.1f} GiB)")
        print(f"计算能力       {properties.major}.{properties.minor}")

    values = torch.ones((16, 16), device=device)
    if (values @ values)[0, 0].item() != 16:
        raise RuntimeError("PyTorch 张量运算检查失败。")
    # 两个框几乎重合，NMS 应该只留下分数更高的第一个框。
    boxes = torch.tensor([[0, 0, 8, 8], [1, 1, 8, 8]], dtype=torch.float32, device=device)
    scores = torch.tensor([0.9, 0.8], device=device)
    if torchvision.ops.nms(boxes, scores, 0.5).tolist() != [0]:
        raise RuntimeError("torchvision NMS 检查失败。")
    print(f"通过，张量运算及 torchvision NMS 均在 {device} 上正常运行。")


if __name__ == "__main__":
    main()
