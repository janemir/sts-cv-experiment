import argparse
import json
import platform
import subprocess
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import yaml

from src.tensorboard_logger import TensorBoardLogger
from src.utils import sha256_file
from src.validate_labels import IMAGE_EXTENSIONS, check_label_file


def git_info() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True,
                                  check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    status = run("status", "--porcelain", "--untracked-files=no")
    return {"commit": run("rev-parse", "HEAD"),
            "uncommitted_changes": None if status is None else bool(status)}


def package_versions() -> dict:
    result = {"python": platform.python_version()}
    for name in ("ultralytics", "torch", "tensorboard"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def check_dataset(data_yaml: Path) -> tuple[dict, dict]:
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = data_yaml.parent
    stats = {}
    for split in ("train", "val", "test"):
        images = [p for p in (root / data[split]).glob("*")
                  if p.suffix.lower() in IMAGE_EXTENSIONS]
        if not images:
            raise SystemExit(f"Нет изображений в split {split}")
        for image in images:
            label = root / "labels" / split / f"{image.stem}.txt"
            if not label.exists():
                raise SystemExit(f"Нет разметки: {label.name}")
            errors = [e for e in check_label_file(label, len(data["names"]))
                      if not e.startswith("пустой")]
            if errors:
                raise SystemExit(f"{label.name}: {errors}")
        stats[split] = len(images)
    return data, stats


def create_run_dir(base: Path, dry_run: bool) -> Path:
    name = datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ("-dryrun" if dry_run else "")
    run_dir = base / name
    run_dir.mkdir(parents=True)
    return run_dir


def train(config: dict, data: dict, data_root: Path, run_dir: Path,
          logger: TensorBoardLogger) -> None:
    from ultralytics import YOLO, settings

    settings.update({"tensorboard": False})  
    resolved = run_dir / "data_resolved.yaml"
    resolved.write_text(
        yaml.safe_dump({"path": str(data_root.resolve()), **data}, allow_unicode=True),
        encoding="utf-8")

    logged = set()

    def on_epoch_end(trainer):
        step = trainer.epoch + 1
        if step > trainer.epochs or step in logged:
            return
        logged.add(step)
        values = trainer.label_loss_items(trainer.tloss, prefix="train")
        logger.metrics({**values, **trainer.metrics}, step)

    params = dict(config)
    model = YOLO(params.pop("model"))
    conf = params.pop("predict_conf")
    model.add_callback("on_fit_epoch_end", on_epoch_end)
    model.train(data=str(resolved.resolve()), project=str(run_dir.resolve()),
                name="train", exist_ok=True, plots=True, **params)

    output = Path(model.trainer.save_dir)
    for path in sorted(output.glob("confusion_matrix*.png")):
        logger.image(f"confusion_matrix/{path.stem}", path)

    images = sorted(p for p in (data_root / data["val"]).iterdir()
                    if p.suffix.lower() in IMAGE_EXTENSIONS)
    best = YOLO(str(model.trainer.best))
    predictions = run_dir / "predictions"
    predictions.mkdir()
    for index, image in enumerate(images):
        result = best.predict(str(image), conf=conf, imgsz=config["imgsz"],
                              device=config["device"], max_det=50, verbose=False)[0]
        target = predictions / f"{image.stem}.jpg"
        result.save(filename=str(target))
        logger.image(f"predictions/{index:02d}", target)
        logger.scalar("predictions/boxes_per_image", len(result.boxes), index)


def main() -> None:
    parser = argparse.ArgumentParser(description="Эксперимент YOLO")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--epochs", type=int, help="переопределить число эпох")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.epochs is not None:
        config["epochs"] = args.epochs
    data, stats = check_dataset(args.data)
    run_dir = create_run_dir(args.runs, args.dry_run)

    manifest = Path("reports/manifest.sha256")
    info = {
        "dry_run": args.dry_run,
        "config": config,
        "code": git_info(),
        "dataset": {"images": stats,
                    "dataset_yaml_sha256": sha256_file(args.data),
                    "manifest_sha256": sha256_file(manifest) if manifest.exists() else None},
        "versions": package_versions(),
    }
    text = json.dumps(info, ensure_ascii=False, indent=2)
    (run_dir / "run_info.json").write_text(text, encoding="utf-8")

    logger = TensorBoardLogger(run_dir / "tensorboard")
    try:
        logger.text("run_info", text)
        for split, count in stats.items():
            logger.scalar(f"dataset/{split}_images", count)
        if args.dry_run:
            print("Dry-run успешен: конфиг и датасет проверены, обучение не запускалось.")
        else:
            train(config, data, args.data.parent, run_dir, logger)
    finally:
        logger.close()
    print(f"Папка запуска: {run_dir}")


if __name__ == "__main__":
    main()
