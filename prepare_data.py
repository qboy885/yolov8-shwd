import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import re
import shutil
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

from common import CLASS_NAMES, DATASET, VOC_CLASSES


SPLITS = ("train", "val", "test")
DEFAULT_VOC = Path("D:/BaiduNetdiskDownload/VOC2028")


def read_splits(voc: Path) -> dict[str, list[str]]:
    splits = {}
    assigned = set()
    for split in SPLITS:
        # 官方已经分了三组。这里按名单取图，检查同一张图有没有混进两组。
        source = voc / "ImageSets" / "Main" / f"{split}.txt"
        ids = source.read_text(encoding="utf-8-sig").split()
        if not ids:
            raise ValueError(f"划分为空：{source}")
        local = set()
        for image_id in ids:
            # 名单里既有 000001，也有 part2_000001。ID 要能直接当文件名用。
            if not re.fullmatch(r"[A-Za-z0-9_-]+", image_id):
                raise ValueError(f"{source} 中有无法识别的图片 ID：{image_id!r}")
            filename_key = image_id.casefold()
            if filename_key in local or filename_key in assigned:
                raise ValueError(f"图片 {image_id} 在 {source} 内重复或出现在其他划分中。")
            local.add(filename_key)
        splits[split] = ids
        assigned.update(local)
    return splits


def convert_annotation(xml_path: Path):
    root = ET.parse(xml_path).getroot()
    width = int(root.findtext("size/width", "0"))
    height = int(root.findtext("size/height", "0"))
    if width <= 0 or height <= 0:
        raise ValueError(f"图片尺寸无效：{xml_path}")

    labels = []
    for obj in root.findall("object"):
        name = obj.findtext("name", "").strip()
        if name not in VOC_CLASSES:
            raise ValueError(f"{xml_path} 中的未知类别：{name!r}")
        try:
            xmin, ymin, xmax, ymax = (
                float(obj.findtext(f"bndbox/{key}", "nan"))
                for key in ("xmin", "ymin", "xmax", "ymax")
            )
        except ValueError as exc:
            raise ValueError(f"{xml_path} 中存在非数字坐标。") from exc
        if not (
            all(math.isfinite(value) for value in (xmin, ymin, xmax, ymax))
            and 1 <= xmin <= xmax <= width
            and 1 <= ymin <= ymax <= height
        ):
            raise ValueError(f"{xml_path} 中的边界框超出图片或坐标无效：{xmin, ymin, xmax, ymax}")

        # 原标注从 1 开始，右下角那一格也算在框内。改成像素边界后再算中心和宽高。
        left, top = xmin - 1, ymin - 1
        xywh = (
            (left + xmax) / (2 * width), (top + ymax) / (2 * height),
            (xmax - left) / width, (ymax - top) / height,
        )
        labels.append((VOC_CLASSES[name], xywh))
    return labels


def save_preview(image_path: Path, label_path: Path, output: Path) -> None:
    from PIL import Image, ImageDraw

    with Image.open(image_path) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    width, height = image.size
    for row in label_path.read_text(encoding="utf-8").splitlines():
        class_id, *coordinates = row.split()
        center_x, center_y, box_w, box_h = map(float, coordinates)
        left, right = (center_x - box_w / 2) * width, (center_x + box_w / 2) * width
        top, bottom = (center_y - box_h / 2) * height, (center_y + box_h / 2) * height
        color = "#0d944a" if class_id == "0" else "#e43a49"
        draw.rectangle((round(left), round(top), round(right) - 1, round(bottom) - 1), outline=color, width=3)
        draw.text((left, max(0, top - 14)), CLASS_NAMES[int(class_id)], fill=color, stroke_fill="white", stroke_width=1)
    image.save(output, quality=90)


def prepare(voc: Path, output: Path, preview_count: int) -> dict:
    splits = read_splits(voc)
    if output.is_relative_to(voc) or voc.is_relative_to(output):
        raise ValueError("输出目录与原始 VOC 目录必须分开。")
    if output.exists():
        raise FileExistsError(f"输出目录已存在：{output}。请用 --out 指定一个新目录。")

    output.parent.mkdir(parents=True, exist_ok=True)
    stats = {}
    # 先写临时目录，遇到坏标注时不会留一个转到一半的 dataset。
    with TemporaryDirectory(prefix=".shwd-", dir=output.parent) as temporary:
        staging = Path(temporary) / "dataset"
        for split, ids in splits.items():
            images = staging / "images" / split
            labels = staging / "labels" / split
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            counts = Counter()
            for image_id in ids:
                image = voc / "JPEGImages" / f"{image_id}.jpg"
                converted = convert_annotation(voc / "Annotations" / f"{image_id}.xml")
                shutil.copyfile(image, images / image.name)
                lines = [f"{index} " + " ".join(f"{x:.8f}" for x in box) + "\n" for index, box in converted]
                (labels / f"{image_id}.txt").write_text("".join(lines), encoding="utf-8")
                counts.update(index for index, _ in converted)
            stats[split] = {
                "images": len(ids),
                "boxes": {name: counts[index] for index, name in CLASS_NAMES.items()},
            }
            print(f"转换完 {split}，{len(ids)} 张图片，框数 {sum(counts.values())}。", flush=True)

        yaml = [f'path: {json.dumps(output.as_posix(), ensure_ascii=False)}']
        yaml.extend(f"{split}: images/{split}" for split in SPLITS)
        yaml.append("names:")
        yaml.extend(f"  {index}: {name}" for index, name in CLASS_NAMES.items())
        (staging / "shwd.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")
        (staging / "conversion.json").write_text(
            json.dumps({"source": str(voc), "splits": stats}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if preview_count:
            previews = staging / "previews"
            previews.mkdir()
            ids = random.Random(42).sample(splits["val"], min(preview_count, len(splits["val"])))
            for image_id in ids:
                image = staging / "images" / "val" / f"{image_id}.jpg"
                label = staging / "labels" / "val" / f"{image_id}.txt"
                save_preview(image, label, previews / image.name)
        staging.rename(output)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="将本地 SHWD Pascal VOC 标注转换为 YOLO 检测数据集。")
    parser.add_argument("--voc", type=Path, default=DEFAULT_VOC)
    parser.add_argument("--out", type=Path, default=DATASET, help="输出到一个尚不存在的目录。")
    parser.add_argument("--preview", type=int, default=8, help="抽查图数量，设为 0 可跳过。")
    args = parser.parse_args()
    if args.preview < 0:
        parser.error("--preview 不能小于 0。")
    try:
        prepare(args.voc.resolve(), args.out.resolve(), args.preview)
    except (OSError, ValueError, ET.ParseError) as exc:
        parser.exit(1, f"转换失败：{exc}\n")
    print(f"训练配置：{args.out.resolve() / 'shwd.yaml'}")


if __name__ == "__main__":
    main()
