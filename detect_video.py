import argparse
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from common import CLASS_NAMES, COLORS, ROOT, check_device, draw_box, load_helmet_model, read_predictions


def opencv_path(path: Path) -> str:
    # 项目在中文目录下。OpenCV 能用英文相对路径时，就少传一段中文路径。
    try:
        relative = os.path.relpath(path)
    except ValueError:
        return str(path)
    return relative if relative.isascii() else str(path)


def render_video(args, model) -> int:
    import cv2

    capture = cv2.VideoCapture(opencv_path(args.source))
    frames = 0
    try:
        if not capture.isOpened():
            raise OSError(f"OpenCV 无法打开视频：{args.source}")
        ok, frame = capture.read()
        if not ok:
            raise OSError(f"无法解码首帧：{args.source}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("源视频帧率无效，请检查文件是否完好。")
        source_height, source_width = frame.shape[:2]
        # 宽高凑成偶数，免得某些编码器自己裁掉最后一行或一列。
        pad_bottom, pad_right = source_height % 2, source_width % 2
        width, height = source_width + pad_right, source_height + pad_bottom
        codec = "mp4v" if args.output.suffix.lower() == ".mp4" else "MJPG"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        # 等编码器收尾后再改成最终文件名，中途报错不会留下半段成品。
        with TemporaryDirectory(prefix=".video-", dir=args.output.parent) as temporary:
            staged = Path(temporary) / f"result{args.output.suffix.lower()}"
            writer = cv2.VideoWriter(opencv_path(staged), cv2.VideoWriter_fourcc(*codec), fps, (width, height))
            try:
                if not writer.isOpened():
                    raise OSError(f"OpenCV 无法用 {codec} 写入视频，请检查目录或换用 .avi 输出。")
                while ok:
                    if frame.shape[:2] != (source_height, source_width):
                        raise ValueError(f"视频在第 {frames + 1} 帧改变了分辨率。")
                    result = model.predict(
                        source=frame, device=args.device, imgsz=args.imgsz, conf=args.conf,
                        iou=args.iou, verbose=False,
                    )[0]
                    for detection in read_predictions(result):
                        index = detection.class_id
                        caption = f"{CLASS_NAMES[index]} {detection.confidence:.2f}"
                        draw_box(frame, detection.box, caption, COLORS[index])
                    if pad_bottom or pad_right:
                        frame = cv2.copyMakeBorder(frame, 0, pad_bottom, 0, pad_right, cv2.BORDER_CONSTANT)
                    writer.write(frame)
                    frames += 1
                    if frames % 100 == 0:
                        print(f"已完成 {frames} 帧。", flush=True)
                    ok, frame = capture.read()
            finally:
                writer.release()
            if not staged.is_file() or staged.stat().st_size == 0:
                raise OSError("编码器没有生成可用的视频文件。")
            staged.rename(args.output)
    finally:
        capture.release()
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description="通过 OpenCV 逐帧读取视频，识别安全帽佩戴状态并保存画框视频。")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True, help="输入视频的文件路径。")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "demo_detected.mp4")
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45, help="过滤重复框的 IoU 阈值。")
    args = parser.parse_args()
    args.source, args.output = args.source.resolve(), args.output.resolve()
    if not args.source.is_file():
        parser.error(f"找不到输入视频：{args.source}")
    if args.output.suffix.lower() not in (".mp4", ".avi"):
        parser.error("--output 请使用 .mp4 或 .avi。")
    if args.output.exists():
        parser.error(f"输出已存在，请用 --output 换一个文件名：{args.output}")
    if args.imgsz <= 0 or not (0 < args.conf <= 1 and 0 < args.iou <= 1):
        parser.error("imgsz 必须为正整数，conf 和 iou 需大于 0 且不超过 1。")
    try:
        check_device(args.device)
        model = load_helmet_model(args.weights)
        frames = render_video(args, model)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"视频处理失败：{exc}\n")
    print(f"已保存 {frames} 帧：{args.output}")


if __name__ == "__main__":
    main()
