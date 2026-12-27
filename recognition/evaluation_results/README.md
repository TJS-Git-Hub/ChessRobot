# Opening validation

[Metrics and model hashes](evaluation_metrics.json) · [Comparison](baseline_vs_finetuned_comparison.png) · [Tiny confusion matrix](confusion_matrix.png)

This replay uses the existing ONNX files. Each of 40 photographs is labelled with the standard opening. A board matches only if all 90 intersections match. Both models receive the same 400 × 450 center crop after RTMPose rectification. Nano uses 280 × 315 pixels and Tiny uses 256 × 256 pixels, before rule refinement or JPEG re-encoding.

The images serve model selection. Historical training materials may overlap with these sources. This comparison cannot establish midgame generalization or robot placement accuracy. A class with zero examples has a null score. Selection scores are also null for this replay because it did not run an epoch. The [historical training curves](loss_and_accuracy_curves.png) are from commit `6509241` and describe the earlier training run.

## Inputs

Use a separate Python 3.10 environment with [training dependencies](../../requirements-training.txt). Training requires CUDA and the corresponding PyTorch build. The replay uses ONNX Runtime on CPU. Prepare the [ONNX models](../models/onnx/README.md) and the original photographs locally. Raw photographs and weights are separate from the source checkout.

- Place `indoor_normal_0001.jpg` through `indoor_normal_0040.jpg` in `recognition/data/raw_dataset/indoor_normal/` in the standard orientation. Verify the opening layout before use.
- Training also needs 400 × 450 backgrounds in `recognition/data/rectified_empty_boards/` and visible 90 × 90 BGRA `single_*.png` cutouts for all 14 classes in `recognition/data/piece_cutouts/<class>/`. The generators exclude board-derived `auto_b*` images.
- The 14-class classifier uses boards 1–30 for training and 31–40 for selection. The 15-class classifier and Tiny use all 40 for selection. Keep historical checkpoints separate when evaluating a new split. Tiny resumes from `recognition/best_layout_swinv2.pth` if present. A fresh run needs the corresponding timm pretrained weights.

## Replay without training

Run from the repository root. This prints the measured counts without writing to the model or report directories.

```python
from pathlib import Path
from torch.utils.data import DataLoader
from recognition.train_swinv2 import paired_validation, evaluate_export

root = Path("recognition")
data, baseline, source = paired_validation(root / "data/raw_dataset/indoor_normal")
model = root / "models/onnx/layout_swinv2_tiny_finetuned.onnx"
report, matrix = evaluate_export(model, DataLoader(data, batch_size=16), baseline, source)
for key in ("baseline_nano", "exported_tiny"):
    scores = report[key]
    print(key, scores["correct_cells"], scores["correct_boards"])
```

The three training scripts check validation coverage and exported predictions before replacing their outputs. To run the input, scoring and publication regressions without private data, use `python -m unittest discover -s tests -p test_training_integrity.py`.
