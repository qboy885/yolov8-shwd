from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
CLASS_NAMES = {0: "helmet", 1: "no_helmet"}
# SHWD 的 person 框标的是没戴帽的头部。
VOC_CLASSES = {"hat": 0, "person": 1}
COLORS = {0: (30, 170, 40), 1: (45, 55, 220)}


@dataclass(frozen=True)
class Detection:
    class_id: int
    box: tuple[float, float, float, float]
    confidence: float = 1.0


def read_predictions(result) -> list[Detection]:
    # 每个框有左上角和右下角坐标，再加分数和类别。一次搬到 CPU 上画图。
    return [
        Detection(int(class_id), (x1, y1, x2, y2), score)
        for x1, y1, x2, y2, score, class_id in result.boxes.data.cpu().tolist()
    ]


def check_device(device: str) -> None:
    import torch

    if device == "cpu":
        return
    if not device.isascii() or not device.isdecimal():
        raise ValueError("--device 请输入单个显卡编号（如 0）或 cpu。")
    if not torch.cuda.is_available() or int(device) >= torch.cuda.device_count():
        raise RuntimeError(f"当前 Python 环境无法使用 CUDA 设备 {device}。请先运行 check_env.py。")


def load_helmet_model(weights: Path):
    from ultralytics import YOLO

    if not weights.is_file():
        raise FileNotFoundError(f"找不到模型权重：{weights}")
    model = YOLO(str(weights), task="detect")
    if model.names != CLASS_NAMES:
        raise ValueError(f"权重类别为 {model.names}，请使用本项目训练得到的 best.pt。")
    return model


def draw_box(image, box, caption: str, color: tuple[int, int, int]) -> None:
    import cv2

    height, width = image.shape[:2]
    x1, y1, x2, y2 = map(round, box)
    x1, x2 = max(0, min(x1, width - 1)), max(0, min(x2, width - 1))
    y1, y2 = max(0, min(y1, height - 1)), max(0, min(y2, height - 1))
    thickness = max(1, round(min(width, height) / 350))
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.38, min(width, height) / 1050)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    (text_width, text_height), baseline = cv2.getTextSize(caption, font, scale, thickness)
    # 框挨着画面边缘时，把文字往里挪一点。
    text_x = max(0, min(x1, width - text_width - 6))
    text_y = min(height - 1, max(text_height + 3, y1 - baseline - 3))
    cv2.rectangle(
        image, (text_x, max(0, text_y - text_height - 3)),
        (min(width - 1, text_x + text_width + 6), min(height - 1, text_y + baseline + 2)),
        color, -1,
    )
    cv2.putText(image, caption, (text_x + 3, text_y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
