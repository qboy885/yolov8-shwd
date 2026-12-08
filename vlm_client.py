"""把候选框对应的两张图发给本机 Ollama，返回可记录的复核结论。"""

from base64 import b64encode
from dataclasses import dataclass
import json
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

import cv2


MODEL = "qwen3-vl:4b-instruct-q4_K_M"
STATUS = ("helmet", "no_helmet", "not_head", "uncertain")
SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": list(STATUS)},
        "reason": {"type": "string"},
    },
    "required": ["status", "reason"],
    "additionalProperties": False,
}
PROMPT = (
    "两张图是同一个视频画面。图一白框标出检测器的候选区域，图二是候选的局部放大图。"
    "检测框可能框到其他物体，先根据图一判定框内目标是否是人的头部，再结合图二判断佩戴状态。"
    "只看白框内目标，框旁边的人和安全帽不算。"
    "框内明确是设备、容器、把手、反光、背景或单独放置的帽子，没有人的头部，选 not_head。"
    "确认是人头且戴工地安全帽，选 helmet；确认是人头且没戴工地安全帽，选 no_helmet。"
    "遮挡、模糊或证据不足，无法确定是不是人头或佩戴状态，选 uncertain。"
    "输出 JSON，status 是这四个值之一，reason 用一句中文描述白框内的证据。"
)


@dataclass(frozen=True)
class Review:
    status: str
    reason: str
    elapsed_ms: float


class ReviewerError(RuntimeError):
    pass


def evidence_images(frame, box, frame_side=704):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box
    left, top = max(0, int(x1)), max(0, int(y1))
    right, bottom = min(width, int(x2 + 0.99)), min(height, int(y2 + 0.99))
    if left >= right or top >= bottom:
        raise ValueError("头部框超出图像或没有面积。")

    # 裁剪保留一点帽檐和肩部。白框只画在全图，裁剪保留原始像素。
    margin = max(4, round(max(right-left, bottom-top) * 0.13))
    crop = frame[max(0, top-margin):min(height, bottom+margin),
                 max(0, left-margin):min(width, right+margin)].copy()
    scale = min(1.0, frame_side / max(width, height))
    context = cv2.resize(frame, (max(1, round(width*scale)), max(1, round(height*scale))),
                         interpolation=cv2.INTER_AREA) if scale < 1 else frame.copy()
    p1, p2 = (round(left*scale), round(top*scale)), (round((right-1)*scale), round((bottom-1)*scale))
    cv2.rectangle(context, p1, p2, (30, 30, 30), 3)
    cv2.rectangle(context, p1, p2, (255, 255, 255), 1)
    return context, crop


def jpeg(image):
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 91])
    if not ok:
        raise ReviewerError("图像编码失败。")
    return buffer.tobytes()


class OllamaReviewer:
    def __init__(self, model=MODEL, endpoint="http://127.0.0.1:11434", timeout=60):
        self.model = model
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout
        self.opener = build_opener(ProxyHandler({}))

    def post(self, path, body, timeout):
        request = Request(self.endpoint + path, data=json.dumps(body).encode("utf-8"),
                          headers={"Content-Type": "application/json"}, method="POST")
        try:
            with self.opener.open(request, timeout=timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            try:
                detail = json.loads(exc.read()).get("error", "")
            except (ValueError, AttributeError):
                detail = ""
            raise ReviewerError(f"Ollama HTTP {exc.code} {str(detail)[:180]}".strip()) from exc
        except (URLError, OSError, ValueError) as exc:
            raise ReviewerError(f"Ollama 请求失败：{exc}") from exc

    def check(self):
        details = self.post("/api/show", {"model": self.model}, min(10, self.timeout))
        if "vision" not in details.get("capabilities", []):
            raise ReviewerError(f"{self.model} 未声明 vision 能力，请换成 Qwen3-VL。")

    def review(self, frame, box):
        start = perf_counter()
        context, crop = evidence_images(frame, box)
        longest = max(crop.shape[:2])
        scale = min(2.0, max(1.0, 224 / longest)) if longest <= 448 else 448 / longest
        if scale != 1:
            crop = cv2.resize(crop, (max(1, round(crop.shape[1]*scale)), max(1, round(crop.shape[0]*scale))),
                              interpolation=cv2.INTER_LINEAR if scale > 1 else cv2.INTER_AREA)
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": PROMPT,
                          "images": [b64encode(jpeg(image)).decode("ascii") for image in (context, crop)]}],
            "format": SCHEMA, "stream": False,
            "options": {"num_ctx": 4096, "num_predict": 160, "temperature": 0},
            "keep_alive": "2m",
        }
        result = self.post("/api/chat", payload, self.timeout)
        try:
            parsed = json.loads(result["message"]["content"])
            status, reason = parsed["status"], parsed["reason"]
            if status not in STATUS or not isinstance(reason, str) or not reason.strip():
                raise ValueError("status 或 reason 不符合约定")
        except (KeyError, TypeError, ValueError) as exc:
            raise ReviewerError("模型没有返回合法复核 JSON。") from exc
        return Review(status, reason.strip()[:180], round(1000*(perf_counter()-start), 1))
