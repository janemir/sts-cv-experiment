import argparse
import random
import re
import shutil
from collections import Counter
from pathlib import Path

import yaml

from src.utils import read_classes, sha256_file
from src.validate_labels import IMAGE_EXTENSIONS, check_image, check_label_file

SPLITS = ("train", "val", "test")
GROUP_PATTERNS = (
    r"^(\d+ - .+)_\d+$",
    r"^\d+_(9aug\d+|\d{12})$",
    r"^(\d{2}-\d{2}-\d{4}) \d+$",
    r"^(?:Снимок экрана от|Screenshot from) (\d{4}-\d{2}-\d{2})",

)


def group_key(stem: str) -> str:
    for pattern in GROUP_PATTERNS:
        if match := re.match(pattern, stem):
            return match.group(1)
    return stem


def split_names(names, seed, val=0.15, test=0.15) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for name in sorted(names):
        groups.setdefault(group_key(Path(name).stem), []).append(name)
    ordered = list(groups.values())
    random.Random(seed).shuffle(ordered)
    ordered.sort(key=len, reverse=True)
    total = sum(map(len, ordered))
    targets = {"train": total * (1 - val - test), "val": total * val, "test": total * test}
    result = {split: [] for split in SPLITS}
    for group in ordered:
        split = max(SPLITS, key=lambda s: targets[s] - len(result[s]))
        result[split].extend(group)
    return {split: sorted(files) for split, files in result.items()}


def prepare(source: Path, labels_dir: Path, output: Path, reports: Path, seed: int) -> None:
    if output.resolve() in (source.resolve(), labels_dir.resolve().parent):
        raise SystemExit("--output не должен совпадать с папкой исходных данных")
    classes = read_classes(source)
    images = {p.name: p for p in (source / "images").iterdir()
              if p.suffix.lower() in IMAGE_EXTENSIONS}

    problems = []
    if len({p.stem for p in images.values()}) != len(images):
        problems.append("есть изображения с одинаковыми именами")
    for name, path in sorted(images.items()):
        label = labels_dir / f"{path.stem}.txt"
        if error := check_image(path):
            problems.append(f"{name}: {error}")
        if not label.exists():
            problems.append(f"{name}: нет разметки")
        else:
            problems.extend(f"{label.name}: {e}" for e in check_label_file(label, len(classes))
                            if not e.startswith("пустой"))
    if problems:
        raise SystemExit("Датасет не прошёл проверку:\n" + "\n".join(problems))

    splits = split_names(images, seed)
    for folder in ("images", "labels"):
        shutil.rmtree(output / folder, ignore_errors=True)

    stats = {}
    for split, names in splits.items():
        image_dir, label_dir = output / "images" / split, output / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        counts = Counter()
        for name in names:
            shutil.copyfile(images[name], image_dir / name)
            stem = Path(name).stem
            text = (labels_dir / f"{stem}.txt").read_text(encoding="utf-8-sig")
            lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
            (label_dir / f"{stem}.txt").write_bytes("".join(f"{l}\n" for l in lines).encode())
            counts.update(int(line.split()[0]) for line in lines)
        stats[split] = (len(names), counts)

    config = {"train": "images/train", "val": "images/val", "test": "images/test",
              "names": dict(enumerate(classes))}
    (output / "dataset.yaml").write_bytes(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True).encode())

    reports.mkdir(parents=True, exist_ok=True)
    write_report(reports / "dataset_report.md", classes, splits, stats, seed)
    files = [output / "dataset.yaml", *(output / "images").rglob("*"),
             *(output / "labels").rglob("*.txt")]
    entries = sorted((p.relative_to(output).as_posix(), p) for p in files if p.is_file())
    (reports / "manifest.sha256").write_bytes(
        "".join(f"{sha256_file(p)}  {rel}\n" for rel, p in entries).encode())
    print({split: stats[split][0] for split in SPLITS})


def write_report(path, classes, splits, stats, seed) -> None:
    lines = ["# Отчёт по данным", "", f"Seed разбиения: {seed}", "",
             "| Split | Изображений | Боксов |", "|---|---|---|"]
    lines += [f"| {s} | {n} | {sum(c.values())} |" for s, (n, c) in stats.items()]
    lines += ["", "## Боксы по классам", "",
              "| ID | Класс | train | val | test |", "|---|---|---|---|---|"]
    lines += [f"| {i} | {name} | " + " | ".join(str(stats[s][1][i]) for s in SPLITS) + " |"
              for i, name in enumerate(classes)]
    lines += ["", "## Состав разбиения"]
    for split, names in splits.items():
        lines += ["", f"### {split}", ""] + [f"- {name}" for name in names]
    path.write_bytes(("\n".join(lines) + "\n").encode())


def main() -> None:
    parser = argparse.ArgumentParser(description="Подготовка датасета")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--labels", type=Path, default=Path("annotations_fixed/labels"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(args.input, args.labels, args.output, args.reports, args.seed)


if __name__ == "__main__":
    main()
