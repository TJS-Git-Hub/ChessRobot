"""Legacy single-class YOLO localization, independent of the Gen4 ONNX pipeline."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
DATA_YAML = ROOT / "data/data.yaml"
BASE_MODEL = ROOT / "models/best.pt"


def validate_dataset(path):
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if (not isinstance(config, dict) or config.get("nc") != 1
            or config.get("names") != ["piece"] or "path" in config):
        raise ValueError("Expected a single piece class with paths relative to data.yaml")
    for split in ("train", "val", "test"):
        relative = Path(config[split])
        if relative.is_absolute() or ".." in relative.parts or relative.name != "images":
            raise ValueError(f"{split}: expected a relative images directory")
        folder = path.parent / relative
        labels = folder.parent / "labels"
        images = {f.stem for f in folder.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")}
        if not images or images != {f.stem for f in labels.glob("*.txt")}:
            raise ValueError(f"{split}: expected one label file per image")
        boxes = 0
        for name in images:
            source = labels / (name + ".txt")
            for row in source.read_text(encoding="utf-8-sig").splitlines():
                fields = row.split()
                if not fields:
                    continue
                if len(fields) != 5 or fields[0] != "0":
                    raise ValueError(f"Expected class 0 and a YOLO box in {source}")
                x, y, w, h = map(float, fields[1:])
                if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                    raise ValueError(f"Invalid YOLO box in {source}")
                boxes += 1
        if not boxes:
            raise ValueError(f"{split}: no piece annotations")


def start_v6_evolution():
    validate_dataset(DATA_YAML)
    from ultralytics import YOLO

    model = YOLO(str(BASE_MODEL))
    if model.names != {0: "piece"}:
        raise ValueError("Expected single-class piece localization weights")
    print("Training the single-class piece locator at 1280 pixels")
    model.train(
        data=str(DATA_YAML),
        epochs=200,
        imgsz=1280,
        batch=4,
        device=0,
        lr0=0.0003,
        patience=50,

        # --- 极限增强参数 ---
        degrees=45.0,
        translate=0.15,
        scale=0.6,
        shear=15.0,
        perspective=0.001,
        fliplr=0.5,
        flipud=0.5,

        # --- 核心分类与遮挡增强 ---
        mosaic=1.0,
        mixup=0.2,
        erasing=0.4,
        copy_paste=0.2,

        # --- 颜色与光效（严禁 grayscale） ---
        hsv_h=0.0,
        hsv_s=0.5,
        hsv_v=0.4,

        # --- 优化策略 ---
        cls=2.5,
        label_smoothing=0.1,
        name="Chess_piece_localization_1280",
        exist_ok=False,
        plots=True
    )


if __name__ == '__main__':
    from multiprocessing import freeze_support

    freeze_support()
    start_v6_evolution()
