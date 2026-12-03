import argparse
import math
from collections import Counter
from pathlib import Path

from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
EPS = 1e-6


def check_line(line: str, num_classes: int) -> list[str]:
    parts = line.split()
    if len(parts) != 5:
        return [f"ожидалось 5 значений, получено {len(parts)}"]
    try:
        class_id = int(parts[0])
        x, y, w, h = (float(v) for v in parts[1:])
    except ValueError:
        return ["значения не являются числами нужного типа"]
    if not all(math.isfinite(v) for v in (x, y, w, h)):
        return ["координаты содержат nan или inf"]

    errors = []
    if not 0 <= class_id < num_classes:
        errors.append(f"неизвестный класс {class_id}")
    if not all(0 <= v <= 1 for v in (x, y, w, h)):
        errors.append("координаты вне диапазона [0, 1]")
    if w <= 0 or h <= 0:
        errors.append("ширина и высота должны быть больше нуля")
    if (x - w / 2 < -EPS or x + w / 2 > 1 + EPS
            or y - h / 2 < -EPS or y + h / 2 > 1 + EPS):
        errors.append("бокс выходит за границы изображения")
    return errors


def check_label_file(path: Path, num_classes: int) -> list[str]:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return ["файл не читается в UTF-8"]
    errors, seen = [], set()
    for number, line in enumerate(text.splitlines(), start=1):
        key = tuple(line.split())
        if not key:
            continue
        errors.extend(f"строка {number}: {e}" for e in check_line(line, num_classes))
        if key in seen:
            errors.append(f"строка {number}: дубликат бокса")
        seen.add(key)
    if not seen:
        errors.append("пустой файл, проверить вручную")
    return errors


def check_image(path: Path) -> str | None:
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()  # полное декодирование для проверки обрезанных файлов
    except Exception as error:
        return f"битое изображение: {error}"
    return None


def validate_dataset(root: Path) -> list[tuple[str, str]]:
    text = (root / "classes.txt").read_text(encoding="utf-8-sig")
    classes = [c.strip() for c in text.splitlines() if c.strip()]
    images = sorted(p for p in (root / "images").iterdir()
                    if p.suffix.lower() in IMAGE_EXTENSIONS)
    labels = {p.stem: p for p in sorted((root / "labels").glob("*.txt"))}
    stems = Counter(p.stem for p in images)

    issues = []
    for image in images:
        if stems[image.stem] > 1:
            issues.append((image.name, "несколько изображений с одним именем"))
        if error := check_image(image):
            issues.append((image.name, error))
        label = labels.get(image.stem)
        if label is None:
            issues.append((image.name, "нет файла разметки, проверить вручную"))
            continue
        issues.extend((label.name, e) for e in check_label_file(label, len(classes)))
    for stem in sorted(labels.keys() - stems.keys()):
        issues.append((labels[stem].name, "разметка без изображения"))
    return issues


def main() -> None:
    parser = argparse.ArgumentParser(description="Проверка YOLO-разметки")
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    issues = validate_dataset(args.input)
    for name, problem in issues:
        print(f"{name}: {problem}")
    print(f"Найдено замечаний: {len(issues)}")


if __name__ == "__main__":
    main()
