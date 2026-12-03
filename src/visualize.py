import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from src.validate_labels import IMAGE_EXTENSIONS

COLORS = ["red", "lime", "blue", "yellow", "magenta", "cyan",
          "orange", "purple", "white", "pink", "green"]


def yolo_to_pixels(x, y, w, h, width, height):
    return ((x - w / 2) * width, (y - h / 2) * height,
            (x + w / 2) * width, (y + h / 2) * height)


def draw_boxes(image_path: Path, label_path: Path, classes: list[str]) -> Image.Image:
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    draw = ImageDraw.Draw(image)
    line_width = max(2, image.width // 600)
    text = label_path.read_text(encoding="utf-8-sig") if label_path.exists() else ""
    for number, line in enumerate(text.splitlines(), start=1):
        parts = line.split()
        if not parts:
            continue
        try:
            class_id = int(parts[0])
            x, y, w, h = map(float, parts[1:])
            left, top, right, bottom = yolo_to_pixels(x, y, w, h, *image.size)
            name = classes[class_id] if 0 <= class_id < len(classes) else "UNKNOWN"
            color = COLORS[class_id % len(COLORS)]
            draw.rectangle((left, top, right, bottom), outline=color, width=line_width)
            # номер строки нужен для быстрого поиска кривого бокса в .txt
            draw.text((left + 3, top + 3), f"{number}:{name}", fill=color,
                      font_size=max(12, image.width // 120),
                      stroke_width=2, stroke_fill="black")
        except ValueError as error:
            print(f"{label_path.name}, строка {number} пропущена: {error}")
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description="Визуализация боксов")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/samples"))
    args = parser.parse_args()
    classes = (args.input / "classes.txt").read_text(encoding="utf-8-sig").split()
    args.output.mkdir(parents=True, exist_ok=True)
    for path in sorted((args.input / "images").iterdir()):
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label = args.input / "labels" / f"{path.stem}.txt"
        try:
            image = draw_boxes(path, label, classes)
        except OSError as error:
            print(f"{path.name}: не удалось открыть: {error}")
            continue
        image.thumbnail((1600, 1600))
        image.save(args.output / f"{path.stem}.jpg", quality=85)
    print(f"Готово: {args.output}")


if __name__ == "__main__":
    main()
