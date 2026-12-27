"""Data and publication checks shared by the three offline training scripts."""

from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np
import onnxruntime as ort
import torch


def require_exporter():
    try:
        import onnx  # noqa: F401 - check protobuf compatibility before launching a long run
    except ImportError as error:
        raise RuntimeError("Check ONNX and protobuf in the training environment "
                           "(requirements-training.txt)") from error


def read_image(path, shape=None):
    path = Path(path)
    raw = path.read_bytes()
    if not raw or (path.suffix.lower() in (".jpg", ".jpeg") and not raw.endswith(b"\xff\xd9")):
        raise ValueError(f"Empty or truncated image: {path}")
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if (image is None or image.dtype != np.uint8 or image.ndim != 3
            or (shape is None and image.shape[2] != 3)
            or (shape is not None and image.shape != shape)):
        raise ValueError(f"Unreadable image or unexpected dimensions: {path}")
    return image


def validate_materials(boards, pieces, classes):
    if not boards or any(b.shape != (450, 400, 3) or b.dtype != np.uint8 for b in boards):
        raise ValueError("Expected 400 x 450 BGR backgrounds")
    for name in classes:
        if not pieces.get(name):
            raise ValueError(f"Missing single_*.png cutouts for {name}")
        for chip in pieces[name]:
            if (chip.shape != (90, 90, 4) or chip.dtype != np.uint8
                    or not chip[:, :, 3].any()):
                raise ValueError(f"Expected visible 90 x 90 BGRA cutouts for {name}")


def load_materials(backgrounds, cutouts, classes):
    # auto_b* comes from the same opening photographs used in validation.
    classes = tuple(classes)
    boards = [read_image(f, (450, 400, 3)) for f in sorted(Path(backgrounds).iterdir())
              if f.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    pieces = {}
    for name in classes:
        unique = {}
        for source in sorted((Path(cutouts) / name).glob("single_*.png")):
            chip = read_image(source, (90, 90, 4))
            unique.setdefault(hashlib.sha256(chip).digest(), chip)
        pieces[name] = list(unique.values())
    validate_materials(boards, pieces, classes)
    return boards, pieces


def opening_boards(recognizer, directory, indices, seen=None):
    """Reject missing boards and repeated source pixels, including across splits."""
    from localization.live_vision import geometry_reason

    if seen is None:
        seen = set()
    indices = tuple(indices)
    if not indices:
        raise ValueError("No opening boards requested")
    for index in indices:
        path = Path(directory) / f"indoor_normal_{index:04d}.jpg"
        image = read_image(path)
        digest = hashlib.sha256(image).digest()
        if digest in seen:
            raise ValueError(f"Duplicate opening image: {path}")
        seen.add(digest)
        corners, scores = recognizer.predict_corners(image)
        error = geometry_reason(corners, scores, image.shape)
        if error:
            raise ValueError(f"{path}: {error}")
        warped, _ = recognizer.warp_chessboard(image, corners)
        if warped.shape != (500, 450, 3) or warped.dtype != np.uint8:
            raise ValueError(f"Invalid warp: {path}")
        yield index, warped


def require_count(actual, expected):
    if actual <= 0 or actual != expected:
        raise ValueError(f"Incomplete dataset: {actual} of {expected}")


def check_batch(logits, labels, classes, *, board=False):
    shape = (len(logits), 90) if board else (len(logits),)
    if (not len(logits) or logits.shape != (*shape, classes) or labels.shape != shape
            or labels.dtype != torch.long or not logits.is_floating_point()
            or not torch.isfinite(logits).all() or labels.min() < 0 or labels.max() >= classes):
        raise ValueError("Invalid predictions or target labels")


def check_loss(loss):
    if not torch.isfinite(loss).all():
        raise ValueError("Non-finite loss")


def save_checkpoint(model, path):
    state = model.state_dict()
    if not all(torch.isfinite(t).all() for t in state.values()):
        raise ValueError("Non-finite checkpoint")
    torch.save(state, path)


def exported_predictions(path, loader, classes, *, board=False):
    """Exercise the exported graph on the validation inputs, before publication."""
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    results = []
    for images, targets, *_ in loader:
        outputs, = session.run(None, {name: images.numpy()})
        logits = torch.from_numpy(outputs)
        check_batch(logits, targets, classes, board=board)
        results.append(logits.argmax(-1).numpy())
    require_count(sum(map(len, results)), len(loader.dataset))
    return np.concatenate(results)


def export_patches(model, checkpoint, path, device, loader, classes):
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()
    torch.onnx.export(
        model, torch.zeros(1, 3, 64, 64, device=device), str(path),
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        opset_version=14,
    )
    exported_predictions(path, loader, classes)


@contextmanager
def staged_outputs(root):
    """Keep the previous model and reports until validation and export succeed."""
    root = Path(root)
    with tempfile.TemporaryDirectory(dir=root, prefix=".training-") as temp:
        stage = Path(temp)
        (stage / "models" / "onnx").mkdir(parents=True)
        yield stage
        outputs = [p.relative_to(stage) for p in stage.rglob("*") if p.is_file()]
        if not outputs or any(not (stage / p).stat().st_size for p in outputs):
            raise ValueError("Empty training output")
        replaced = []
        try:
            for rel in outputs:
                target, backup = root / rel, stage / "previous" / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(target, backup)
                os.replace(stage / rel, target)
                replaced.append(rel)
        except OSError:
            for rel in reversed(replaced):
                backup = stage / "previous" / rel
                if backup.exists():
                    os.replace(backup, root / rel)
                else:
                    (root / rel).unlink()
            raise
