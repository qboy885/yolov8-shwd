"""视频候选跟踪和标注图评测共用分流规则。"""

from collections import Counter
from dataclasses import dataclass
import math

from common import CLASS_NAMES, Detection, read_predictions
from review_errors import iou, match_boxes
from vlm_client import ReviewerError


@dataclass
class Track:
    id: int
    detection: Detection
    frame: int
    last_review_frame: int = -1
    cached_review: tuple[int, object] | None = None


class Tracker:
    def __init__(self, max_gap, min_iou=0.25):
        self.tracks = {}
        self.next_id = 1
        self.max_gap = max_gap
        self.min_iou = min_iou

    def update(self, frame, detections):
        self.tracks = {key: track for key, track in self.tracks.items() if frame-track.frame <= self.max_gap}
        # 类别跳变也应保留同一轨迹，所以这里按位置关联。
        options = sorted((iou(track.detection.box, det.box), tid, index)
                         for tid, track in self.tracks.items() for index, det in enumerate(detections))
        taken, assign = set(), {}
        for overlap, tid, index in reversed(options):
            if overlap < self.min_iou:
                break
            if tid not in taken and index not in assign:
                taken.add(tid)
                assign[index] = tid
        for index, detection in enumerate(detections):
            tid = assign.get(index)
            if tid is None:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = Track(tid, detection, frame)
                changed = False
            else:
                track = self.tracks[tid]
                changed = track.detection.class_id != detection.class_id
                track.detection, track.frame = detection, frame
            yield self.tracks[tid], changed


class ReviewGate:
    def __init__(self, reviewer, cooldown_frames=0, max_calls=0):
        self.reviewer = reviewer
        self.cooldown_frames = cooldown_frames
        self.max_calls = max_calls
        self.stats = Counter()
        self.durations = []

    def decide(self, frame, detection, strong_conf, changed=False, track=None):
        raw = CLASS_NAMES[detection.class_id]
        if detection.confidence >= strong_conf and not changed:
            return self.result(raw, "yolo", "")
        self.stats["routed"] += 1
        if self.reviewer is None:
            return self.result("uncertain", "model_disabled", "未调用视觉模型。")
        if track and 0 <= track.last_review_frame and track.frame-track.last_review_frame < self.cooldown_frames:
            if track.cached_review and track.cached_review[0] == detection.class_id:
                previous = track.cached_review[1]
                return self.result(previous.status, "vlm_cached", previous.reason)
            return self.result("uncertain", "cooldown", "同一轨迹的复核间隔尚未结束。")
        if self.max_calls and self.stats["calls"] >= self.max_calls:
            return self.result("uncertain", "budget", "本次视频的复核次数已达到上限。")
        self.stats["calls"] += 1
        if track:
            track.last_review_frame = track.frame
            track.cached_review = None
        try:
            result = self.reviewer.review(frame, detection.box)
        except ReviewerError as exc:
            self.stats["errors"] += 1
            return self.result("uncertain", "vlm_error", str(exc))
        self.durations.append(result.elapsed_ms)
        if track:
            track.cached_review = (detection.class_id, result)
        self.stats["relabeled"] += result.status in CLASS_NAMES.values() and result.status != raw
        return self.result(result.status, "vlm", result.reason, result.elapsed_ms)

    def result(self, status, route, reason, elapsed_ms=None):
        self.stats[f"route_{route}"] += 1
        self.stats["uncertain"] += status == "uncertain"
        self.stats["not_head"] += status == "not_head"
        return {"status": status, "route": route, "reason": reason, "elapsed_ms": elapsed_ms}

    def summary(self):
        values = sorted(self.durations)
        return {**{key: self.stats[key] for key in ("routed", "calls", "errors", "relabeled", "uncertain", "not_head")},
                "routes": {k[6:]: v for k, v in self.stats.items() if k.startswith("route_")},
                "mean_vlm_ms": round(sum(values)/len(values), 1) if values else None,
                "p95_vlm_ms": values[(95*len(values)+99)//100-1] if values else None}


def predict_candidates(model, frame, args):
    result = model.predict(source=frame, device=args.device, imgsz=args.imgsz,
                           conf=args.proposal_conf, iou=args.nms_iou, verbose=False)[0]
    height, width = frame.shape[:2]
    return [d for d in read_predictions(result)
            if all(math.isfinite(value) for value in (*d.box, d.confidence))
            and 0 <= d.box[0] < d.box[2] <= width and 0 <= d.box[1] < d.box[3] <= height]


def tally(ground_truth, predictions, threshold):
    matches, missed, false = match_boxes(ground_truth, predictions, threshold)
    counts = Counter((kind, CLASS_NAMES[det.class_id]) for kind, group in
                     (("tp", matches), ("fn", missed), ("fp", false)) for det in group)
    return {f"{kind}_{label}": counts[kind, label]
            for label in CLASS_NAMES.values() for kind in ("tp", "fn", "fp")}


def recovered_detection(detection, decision):
    if decision["status"] not in CLASS_NAMES.values():
        return None
    return Detection(int(decision["status"] == "no_helmet"), detection.box, detection.confidence)
