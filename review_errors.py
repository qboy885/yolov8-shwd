import argparse
from collections import Counter
import csv
from pathlib import Path

from common import CLASS_NAMES, DATASET, ROOT, Detection, check_device, draw_box, load_helmet_model, read_predictions


def read_labels(path: Path, width: int, height: int) -> list[Detection]:
    detections = []
    for row in path.read_text(encoding="utf-8").splitlines():
        class_id, x, y, w, h = row.split()
        x, y = float(x) * width, float(y) * height
        w, h = float(w) * width, float(h) * height
        detections.append(Detection(int(class_id), (x - w / 2, y - h / 2, x + w / 2, y + h / 2)))
    return detections


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    intersection = (
        max(0, min(ax2, bx2) - max(ax1, bx1))
        * max(0, min(ay2, by2) - max(ay1, by1))
    )
    if intersection == 0:
        return 0.0
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - intersection
    return intersection / union


def match_boxes(ground_truth, predictions, threshold: float):
    unmatched = set(range(len(ground_truth)))
    false_positives = []
    matches = []
    # 高分框先配，同类真值只能用一次。重复画了一个框也会算误报。
    for prediction in sorted(predictions, key=lambda item: item.confidence, reverse=True):
        best_overlap, best_index = max(
            (
                (iou(prediction.box, ground_truth[index].box), index)
                for index in unmatched
                if prediction.class_id == ground_truth[index].class_id
            ),
            default=(0.0, -1),
        )
        if best_overlap >= threshold:
            unmatched.remove(best_index)
            matches.append(ground_truth[best_index])
        else:
            false_positives.append(prediction)
    misses = [ground_truth[index] for index in sorted(unmatched)]
    return matches, misses, false_positives


def review(args) -> None:
    import cv2

    images = args.data_dir / "images" / args.split
    labels = args.data_dir / "labels" / args.split
    if not images.is_dir() or not labels.is_dir():
        raise FileNotFoundError(f"找不到 {args.split} 的图片或标注目录，请先转换数据。")
    if args.out.exists():
        raise FileExistsError(f"输出目录已存在，请换一个 --out：{args.out}")

    check_device(args.device)
    model = load_helmet_model(args.weights)
    args.out.mkdir(parents=True)
    if args.max_saves:
        (args.out / "images").mkdir()
    fields = ["tp", "fn", "fp", "small_fn"]
    report_fields = [f"{field}_{name}" for field in fields for name in CLASS_NAMES.values()]
    totals = Counter()
    processed = saved = 0
    results = model.predict(
        source=str(images), stream=True, batch=4, device=args.device, imgsz=args.imgsz,
        conf=args.conf, iou=args.nms_iou, verbose=False,
    )
    with (args.out / "errors.csv").open("w", encoding="utf-8-sig", newline="") as summary:
        writer = csv.DictWriter(summary, fieldnames=["image", "review_image", *report_fields])
        writer.writeheader()
        for result in results:
            filename = Path(result.path).name
            height, width = result.orig_shape
            ground_truth = read_labels(labels / f"{Path(filename).stem}.txt", width, height)
            matches, misses, extras = match_boxes(ground_truth, read_predictions(result), args.match_iou)
            # 小框按面积统计，远近和遮挡情况还是要打开图确认。
            small_misses = [
                item for item in misses
                if (item.box[2] - item.box[0]) * (item.box[3] - item.box[1]) < args.small_area * width * height
            ]
            counts = {}
            for field, detections in zip(fields, (matches, misses, extras, small_misses)):
                per_class = Counter(item.class_id for item in detections)
                counts.update({f"{field}_{name}": per_class[index] for index, name in CLASS_NAMES.items()})
            totals.update(counts)
            review_image = ""
            # 图只存前面一批错例，CSV 逐张写，筛选时还有全量记录。
            if (misses or extras) and saved < args.max_saves:
                annotated = result.orig_img.copy()
                for item in matches:
                    draw_box(annotated, item.box, f"GT {CLASS_NAMES[item.class_id]}", (45, 150, 48))
                for item in misses:
                    marker = "FN small" if item in small_misses else "FN"
                    draw_box(annotated, item.box, f"{marker} {CLASS_NAMES[item.class_id]}", (0, 120, 230))
                for item in extras:
                    draw_box(annotated, item.box, f"FP {CLASS_NAMES[item.class_id]} {item.confidence:.2f}", (45, 40, 210))
                review_image = f"images/{Path(filename).stem}.jpg"
                ok, encoded = cv2.imencode(".jpg", annotated)
                if not ok:
                    raise OSError(f"无法编码错例图片：{filename}")
                (args.out / review_image).write_bytes(encoded.tobytes())
                saved += 1
            writer.writerow({"image": filename, "review_image": review_image, **counts})
            processed += 1
            if processed % 100 == 0:
                print(f"已检查 {processed} 张图片。", flush=True)

    if not processed:
        raise RuntimeError(f"没有读取到用于复核的图片：{images}")
    print(f"已检查 {processed} 张，保存 {saved} 张错例图。")
    for field in report_fields:
        print(f"{field}: {totals[field]}")
    print(f"错例清单：{args.out / 'errors.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="在已标注的验证集上匹配预测与真值，输出误检和漏检样例。")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=DATASET)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "review_val")
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float, default=0.45, help="推理时用于过滤重复框的重叠阈值。")
    parser.add_argument("--match-iou", type=float, default=0.5, help="判定预测框是否匹配真值的重叠阈值。")
    parser.add_argument("--small-area", type=float, default=0.01, help="小框相对原图的面积上限。")
    parser.add_argument("--max-saves", type=int, default=30, help="保存的错例图数量上限，CSV 包含全部图片。")
    args = parser.parse_args()
    if args.imgsz <= 0 or args.max_saves < 0:
        parser.error("--imgsz 必须大于 0，--max-saves 不得小于 0。")
    if not all(0 < value <= 1 for value in (args.conf, args.nms_iou, args.match_iou, args.small_area)):
        parser.error("置信度、IoU 和面积比例参数需大于 0 且不超过 1。")
    try:
        review(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"复核失败：{exc}\n")


if __name__ == "__main__":
    main()
