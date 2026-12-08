"""使用已有 YOLO 权重做视频复核，或在同一批 SHWD 图片上比较三种策略。"""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.parse import quote

import cv2
import numpy as np

from common import CLASS_NAMES, DATASET, ROOT, check_device, load_helmet_model
from detect_video import opencv_path
from review_errors import iou, read_labels
from review_pipeline import ReviewGate, Tracker, predict_candidates, recovered_detection, tally
from vlm_client import MODEL, OllamaReviewer, ReviewerError, evidence_images, jpeg


WEIGHTS = ROOT / "runs/shwd_yolov8n/weights/best.pt"
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TEMPLATE = ROOT / "vlm_review_report.html"


def json_file(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_line(handle, row):
    handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def csv_file(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def detector_config(args):
    with args.weights.open("rb") as file:
        checksum = hashlib.sha256()
        for part in iter(lambda: file.read(1 << 20), b""):
            checksum.update(part)
    return {"weights": args.weights.name, "weights_sha256": checksum.hexdigest(),
            "imgsz": args.imgsz, "nms_iou": args.nms_iou, "device": args.device}


def save_evidence(out, record_id, context, crop):
    paths = {"context_image": f"evidence/{record_id}-context.jpg",
             "crop_image": f"evidence/{record_id}-head.jpg"}
    (out / paths["context_image"]).write_bytes(context)
    (out / paths["crop_image"]).write_bytes(crop)
    return paths


class EventCollector:
    def __init__(self, out, max_gap, min_samples):
        self.out = out
        self.active = {}
        self.records = []
        self.max_gap = max_gap
        self.min_samples = min_samples

    def expire(self, frame):
        for tid in [tid for tid, event in self.active.items()
                    if frame-event["end_frame"] > self.max_gap]:
            self.finish(tid)

    def accept(self, row, image):
        tid = row["track_id"]
        if row["status"] in ("helmet", "not_head"):
            self.finish(tid)
            return
        event = self.active.setdefault(tid, {
            "track_id": tid, "start_frame": row["frame"], "start_sec": row["sec"],
            "samples": 0, "no_helmet_samples": 0, "uncertain_samples": 0, "evidence_rank": (-1, -1),
        })
        event["end_frame"], event["end_sec"] = row["frame"], row["sec"]
        event["samples"] += 1
        event["no_helmet_samples"] += row["status"] == "no_helmet"
        event["uncertain_samples"] += row["status"] == "uncertain"
        # 事件证据优先选实际复核过的疑似未戴帽帧。
        rank = (int(row["status"] == "no_helmet"), int(row["route"] == "vlm"))
        if rank > event["evidence_rank"]:
            context, crop = evidence_images(image, row["box"])
            event.update(evidence_rank=rank, evidence=row, context_bytes=jpeg(context), crop_bytes=jpeg(crop))

    def finish(self, track_id):
        event = self.active.pop(track_id, None)
        if not event or event["samples"] < self.min_samples:
            return
        event_id = f"event-{len(self.records)+1:05d}"
        evidence = save_evidence(self.out, event_id, event.pop("context_bytes"), event.pop("crop_bytes"))
        event.pop("evidence_rank")
        event.update(id=event_id, **evidence,
                     status="no_helmet" if event["no_helmet_samples"] else "uncertain")
        self.records.append(event)

    def close(self):
        for tid in list(self.active):
            self.finish(tid)
        return sorted(self.records, key=lambda item: (item["start_frame"], item["track_id"]))


def video_link(source, destination):
    try:
        return quote(Path(os.path.relpath(source, destination)).as_posix())
    except ValueError:
        return source.as_uri()


def run_video(args, model, reviewer, stage):
    capture = cv2.VideoCapture(opencv_path(args.source))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise OSError("视频无法读取或帧率无效。")
        frames_read, frames_sampled, proposals = 0, 0, 0
        (stage / "evidence").mkdir()
        max_gap = max(args.stride, round(args.gap * fps))
        tracker = Tracker(max_gap, args.track_iou)
        events = EventCollector(stage, max_gap, args.min_samples)
        gate = ReviewGate(reviewer, max(1, round(args.cooldown * fps)), args.max_calls)
        reviews = []
        with (stage / "observations.jsonl").open("w", encoding="utf-8") as stream:
            while not args.max_frames or frames_read < args.max_frames:
                if not capture.grab():
                    break
                frame_id = frames_read
                frames_read += 1
                if frame_id % args.stride:
                    continue
                good, frame = capture.retrieve()
                if not good or frame is None:
                    raise OSError(f"无法解码第 {frame_id} 帧。")
                frames_sampled += 1
                detections = predict_candidates(model, frame, args)
                proposals += len(detections)
                events.expire(frame_id)
                for track, changed in tracker.update(frame_id, detections):
                    detection = track.detection
                    decision = gate.decide(frame, detection, args.conf, changed, track)
                    row = {"frame": frame_id, "sec": round(frame_id/fps, 3), "track_id": track.id,
                           "box": [round(x, 2) for x in detection.box],
                           "yolo_status": CLASS_NAMES[detection.class_id],
                           "yolo_confidence": round(detection.confidence, 4),
                           "class_changed": changed, **decision}
                    write_line(stream, row)
                    events.accept(row, frame)
                    # 复核成功和请求失败都保留单次证据，便于回看模型接到了什么。
                    if row["route"] in ("vlm", "vlm_error"):
                        review_id = f"review-{len(reviews)+1:05d}"
                        context, crop = evidence_images(frame, row["box"])
                        evidence = save_evidence(stage, review_id, jpeg(context), jpeg(crop))
                        reviews.append({"id": review_id, "track_id": track.id, "status": row["status"],
                                        "start_sec": row["sec"], "end_sec": row["sec"],
                                        "evidence": row, **evidence})
                if frames_sampled % 20 == 0:
                    print(f"已处理 {frames_sampled} 个采样帧，VLM 调用 {gate.stats['calls']} 次。", flush=True)
    finally:
        capture.release()
    if not frames_sampled:
        raise OSError("没有读到视频帧。")
    records = events.close()
    review = gate.summary()
    overview = {"source": args.source.name, "video_url": video_link(args.source, args.out),
                "fps": fps, "frames_read": frames_read, "frames_sampled": frames_sampled,
                "stride": args.stride, "events": len(records), "model": reviewer.model if reviewer else None,
                "proposals": proposals, "conf": args.conf, "proposal_conf": args.proposal_conf,
                "call_ratio": round(review["calls"]/proposals, 4) if proposals else 0,
                "detector": detector_config(args), **review}
    json_file(stage / "summary.json", overview)
    json_file(stage / "events.json", records)
    json_file(stage / "review_decisions.json", reviews)
    csv_file(stage / "events.csv", records, ("id", "track_id", "status", "start_frame", "end_frame", "start_sec",
                                             "end_sec", "samples", "no_helmet_samples", "uncertain_samples"))
    data = json.dumps({"summary": overview, "events": records, "reviews": reviews},
                      ensure_ascii=False).replace("<", "\\u003c")
    html = TEMPLATE.read_text(encoding="utf-8").replace("__REPORT_DATA__", data)
    (stage / "report.html").write_text(html, encoding="utf-8")
    print(f"采样 {frames_sampled} 帧，输出 {len(records)} 段事件，VLM 调用 {review['calls']} 次。")


def choose_images(args):
    source = args.data_dir / "images" / args.split
    labels = args.data_dir / "labels" / args.split
    if not source.is_dir() or not labels.is_dir():
        raise FileNotFoundError("缺少 SHWD 图片或对应标签。")
    available = {p.name: p for p in sorted(source.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_TYPES}
    if args.image:
        missing = set(args.image)-available.keys()
        if missing:
            raise FileNotFoundError(f"划分里没有这些图片：{sorted(missing)}")
        items = [available[name] for name in dict.fromkeys(args.image)]
    elif args.limit:
        items = sorted(Random(args.seed).sample(list(available.values()), min(args.limit, len(available))))
    else:
        items = list(available.values())
    if not items:
        raise ValueError("找不到可评估的图像。")
    return labels, items


def aggregate(counts):
    values = dict(counts)
    for label in CLASS_NAMES.values():
        tp, fn, fp = (counts[f"{key}_{label}"] for key in ("tp","fn","fp"))
        values[f"precision_{label}"] = tp/(tp+fp) if tp+fp else None
        values[f"recall_{label}"] = tp/(tp+fn) if tp+fn else None
    return values


def run_eval(args, model, reviewer, stage):
    labels, files = choose_images(args)
    methods = ("strict", "relaxed", "hybrid") if reviewer else ("strict", "relaxed")
    totals = {method: Counter() for method in methods}
    rows = []
    gate = ReviewGate(reviewer)
    start = perf_counter()
    with (stage / "reviewed_boxes.jsonl").open("w", encoding="utf-8") as stream:
        for index, path in enumerate(files, 1):
            image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise OSError(f"无法解码：{path}")
            height, width = image.shape[:2]
            truth = read_labels(labels / f"{path.stem}.txt", width, height)
            candidates = predict_candidates(model, image, args)
            strong = [d for d in candidates if d.confidence >= args.conf]
            missed_proposal = sum(not any(iou(t.box, c.box) >= args.match_iou for c in candidates)
                                  for t in truth if t.class_id == 1)
            row = {"image": path.name, "proposals": len(candidates), "no_proposal_no_helmet": missed_proposal}
            pred = {"strict": strong, "relaxed": candidates}
            if reviewer:
                pred["hybrid"] = list(strong)
                for det in candidates:
                    if det.confidence >= args.conf:
                        continue
                    decision = gate.decide(image, det, args.conf)
                    updated = recovered_detection(det, decision)
                    if updated is not None:
                        pred["hybrid"].append(updated)
                    write_line(stream, {"image": path.name, "box": det.box, "yolo_confidence": det.confidence,
                                        "yolo_status": CLASS_NAMES[det.class_id], **decision})
            for method in methods:
                counts = tally(truth, pred[method], args.match_iou)
                totals[method].update(counts)
                row.update({f"{method}_{key}": value for key, value in counts.items()})
            rows.append(row)
            if index % 25 == 0:
                print(f"已评估 {index}/{len(files)} 张，VLM 调用 {gate.stats['calls']} 次。", flush=True)
    stats = gate.summary()
    proposals = sum(row["proposals"] for row in rows)
    summary = {"split": args.split, "images": len(files), "sample": "explicit" if args.image else "random" if args.limit else "all",
               "seed": args.seed, "model": reviewer.model if reviewer else None, "conf": args.conf,
               "proposal_conf": args.proposal_conf, "match_iou": args.match_iou, "proposals": proposals,
               "detector": detector_config(args),
               "no_proposal_no_helmet": sum(row["no_proposal_no_helmet"] for row in rows),
               "vlm_call_ratio": round(stats["calls"]/proposals, 4) if proposals else 0, **stats,
               "wall_seconds": round(perf_counter()-start, 2),
               "methods": {name: aggregate(totals[name]) for name in methods}}
    json_file(stage / "metrics.json", summary)
    csv_file(stage / "per_image.csv", rows, list(rows[0]))
    for method in methods:
        stats = totals[method]
        print(f"{method}: 未戴帽 TP {stats['tp_no_helmet']} / FP {stats['fp_no_helmet']} / FN {stats['fn_no_helmet']}")


def main():
    p = argparse.ArgumentParser(description="YOLOv8 + Qwen3-VL 视频安全帽复核")
    commands = p.add_subparsers(dest="action", required=True)
    video = commands.add_parser("video", help="视频分流、轨迹事件和人工复核页面")
    evaluate = commands.add_parser("eval", help="SHWD 三方案对照")
    for command, default in ((video,"video_review"), (evaluate,"vlm_eval")):
        command.add_argument("--weights", type=Path, default=WEIGHTS)
        command.add_argument("--out", type=Path, default=ROOT/"outputs"/default)
        command.add_argument("--device", default="0")
        command.add_argument("--model", default=MODEL)
        command.add_argument("--endpoint", default="http://127.0.0.1:11434")
        command.add_argument("--timeout", type=float, default=75)
        command.add_argument("--conf", type=float, default=.25)
        command.add_argument("--proposal-conf", type=float, default=.15)
        command.add_argument("--imgsz", type=int, default=640)
        command.add_argument("--nms-iou", type=float, default=.45)
        command.add_argument("--no-vlm", action="store_true")
    video.add_argument("--source", type=Path, default=ROOT/"demo.mp4")
    video.add_argument("--stride", type=int, default=6)
    video.add_argument("--gap", type=float, default=.6)
    video.add_argument("--track-iou", type=float, default=.25)
    video.add_argument("--cooldown", type=float, default=1.0)
    video.add_argument("--max-calls", type=int, default=40, help="0 表示不限")
    video.add_argument("--max-frames", type=int, default=0, help="0 表示整个视频")
    video.add_argument("--min-samples", type=int, default=2)
    evaluate.add_argument("--data-dir", type=Path, default=DATASET)
    evaluate.add_argument("--split", choices=("val","test"), default="val")
    subset = evaluate.add_mutually_exclusive_group()
    subset.add_argument("--limit", type=int, default=0, help="固定种子随机抽样，0 表示整个划分")
    subset.add_argument("--image", action="append", help="指定图片名，可重复")
    evaluate.add_argument("--seed", type=int, default=42)
    evaluate.add_argument("--match-iou", type=float, default=.5)
    args = p.parse_args()
    args.out = args.out.resolve()
    if (not 0 < args.proposal_conf < args.conf <= 1 or not 0 < args.nms_iou <= 1
        or args.imgsz <= 0 or not math.isfinite(args.timeout) or args.timeout <= 0):
        p.error("阈值应满足 0 < proposal-conf < conf <= 1，且尺寸、超时和 NMS 参数有效。")
    if args.action == "video":
        args.source = args.source.resolve()
        if (min(args.stride,args.min_samples) < 1 or min(args.max_calls,args.max_frames) < 0
            or not 0 < args.track_iou <= 1 or any(not math.isfinite(x) or x < 0 for x in (args.gap, args.cooldown))):
            p.error("视频步长、轨迹和调用上限参数无效。")
    elif args.limit < 0 or not 0 < args.match_iou <= 1:
        p.error("抽样数量或匹配阈值无效。")
    try:
        if args.out.exists():
            raise FileExistsError(f"输出已存在，请更换 --out：{args.out}")
        reviewer = None if args.no_vlm else OllamaReviewer(args.model, args.endpoint, args.timeout)
        if reviewer:
            reviewer.check()
        check_device(args.device)
        model = load_helmet_model(args.weights)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.out.parent, prefix=".review-") as tmp:
            stage = Path(tmp)/"result"
            stage.mkdir()
            (run_video if args.action=="video" else run_eval)(args, model, reviewer, stage)
            stage.rename(args.out)
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        p.exit(1, f"运行失败：{exc}\n")
    print(f"输出目录：{args.out}")


if __name__ == "__main__":
    main()
