from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.tensorboard import SummaryWriter

METRIC_TAGS = {
    "metrics/precision(B)": "metrics/precision",
    "metrics/recall(B)": "metrics/recall",
    "metrics/mAP50(B)": "metrics/mAP_0.5",
    "metrics/mAP50-95(B)": "metrics/mAP_0.5_0.95",
}


class TensorBoardLogger:
    def __init__(self, log_dir: Path):
        self.writer = SummaryWriter(str(log_dir))

    def text(self, tag: str, content: str) -> None:
        self.writer.add_text(tag, "\n".join("    " + line for line in content.splitlines()))

    def scalar(self, tag: str, value: float, step: int = 0) -> None:
        self.writer.add_scalar(tag, float(value), step)

    def metrics(self, values: dict, step: int) -> None:
        for name, value in values.items():
            self.scalar(METRIC_TAGS.get(name, name), value, step)
        self.writer.flush()

    def image(self, tag: str, path: Path) -> None:
        with Image.open(path) as source:
            picture = source.convert("RGB")
        picture.thumbnail((1600, 1600))
        self.writer.add_image(tag, np.asarray(picture), dataformats="HWC")

    def close(self) -> None:
        self.writer.close()
