import argparse
from pathlib import Path

from common import DATASET, ROOT, check_device


def main() -> None:
    parser = argparse.ArgumentParser(description="用 YOLOv8n 训练安全帽佩戴检测模型。")
    parser.add_argument("--data", type=Path, default=DATASET / "shwd.yaml")
    parser.add_argument("--weights", default="yolov8n.pt", help="可指定已下载的 YOLOv8n 预训练权重。")
    parser.add_argument("--device", default="0")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--fraction", type=float, default=1.0, help="训练集使用比例，快速试跑可调小。")
    parser.add_argument("--name", default="shwd_yolov8n", help="runs 下的训练目录名称。")
    parser.add_argument("--no-amp", action="store_true", help="关闭自动混合精度。")
    args = parser.parse_args()
    data = args.data.resolve()
    if not data.is_file():
        parser.error(f"找不到 {data}，请先运行 prepare_data.py。")
    if not 0 < args.fraction <= 1:
        parser.error("--fraction 需大于 0 且不超过 1。")
    if min(args.epochs, args.imgsz, args.batch) <= 0 or args.workers < 0:
        parser.error("epochs、imgsz、batch 必须大于 0，workers 不得小于 0。")

    check_device(args.device)
    from ultralytics import YOLO

    # 直接从 YOLOv8n 预训练权重接着学。小样本试跑只用来确认流程能走通。
    model = YOLO(args.weights, task="detect")
    model.train(
        data=str(data), device=args.device, epochs=args.epochs, imgsz=args.imgsz,
        batch=args.batch, workers=args.workers, fraction=args.fraction, seed=42,
        amp=not args.no_amp, project=str(ROOT / "runs"), name=args.name, plots=True,
    )
    print(f"本次最佳权重：{model.trainer.best}")


if __name__ == "__main__":
    # Windows 会重新导入脚本来启动数据加载进程，训练要放在这个入口里。
    main()
