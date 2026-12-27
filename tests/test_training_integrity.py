"""Offline regressions for training. No camera, weights, downloads or GPU required."""
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch

from recognition import dataset_generator as data
from recognition import training_checks as checks


class TrainingIntegrity(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_missing_and_damaged_openings(self):
        with self.assertRaises(FileNotFoundError):
            data.RealValDataset(self.root)
        with self.assertRaises(ValueError):
            data.RealValDataset(crops=[])
        with self.assertRaises(ValueError):
            list(checks.opening_boards(None, self.root, []))
        for raw in (b"", b"not a jpeg", b"junk\xff\xd9"):
            (self.root / "val_0001.jpg").write_bytes(raw)
            with self.assertRaises(ValueError):
                data.RealValDataset(self.root)

    def test_duplicate_images_across_splits(self):
        rec = Mock()
        rec.predict_corners.return_value = (None, None)
        rec.warp_chessboard.return_value = (np.zeros((500, 450, 3), np.uint8), None)
        image = cv2.imencode(".jpg", np.ones((64, 64, 3), np.uint8))[1].tobytes()
        for i in (1, 31):
            (self.root / f"indoor_normal_{i:04d}.jpg").write_bytes(image)
        seen = set()
        with patch("localization.live_vision.geometry_reason", return_value=""):
            list(checks.opening_boards(rec, self.root, [1], seen))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                list(checks.opening_boards(rec, self.root, [31], seen))

    def test_exclude_opening_cutouts_and_fail_on_missing_rook(self):
        board_dir = self.root / "boards"
        board_dir.mkdir()
        board = np.zeros((450, 400, 3), np.uint8)
        (board_dir / "board.jpg").write_bytes(cv2.imencode(".jpg", board)[1].tobytes())
        png = cv2.imencode(".png", np.full((90, 90, 4), 255, np.uint8))[1].tobytes()
        for name in data.CHAR_TO_NAME.values():
            folder = self.root / name
            folder.mkdir()
            (folder / "auto_b1.png").write_bytes(png)
            if name != "red_rook":
                (folder / "single_1.png").write_bytes(png)
        with self.assertRaisesRegex(ValueError, "red_rook"):
            data.SyntheticChessDataset(board_dir, self.root)
        (self.root / "red_rook/single_1.png").write_bytes(png)
        dataset = data.SyntheticChessDataset(board_dir, self.root, is_training=False)
        self.assertEqual(sum(map(len, dataset.cutouts.values())), 14)
        dataset._generate_layout = lambda: data.STANDARD_OPENING
        _, labels = dataset[0]
        self.assertEqual(int((labels == data.CHAR_TO_IDX["R"]).sum()), 2)
        dataset.cutouts["red_rook"].clear()
        with self.assertRaisesRegex(ValueError, "red_rook"):
            dataset[0]

    def test_bad_channels_geometry_and_invisible_pieces(self):
        backgrounds = [np.zeros((450, 400, 3), np.uint8)]
        for shape in ((90, 90, 3), (90, 90, 4), (91, 90, 4)):
            with self.assertRaises(ValueError):
                checks.validate_materials(backgrounds, {"piece": [np.zeros(shape, np.uint8)]}, ["piece"])
        with self.assertRaises(ValueError):
            checks.validate_materials([], {}, [])

    def test_wrong_labels_and_nonfinite_outputs(self):
        for n in (14, 15, 16):
            shape = (2, 90) if n == 16 else (2,)
            logits = torch.zeros((*shape, n))
            labels = torch.zeros(shape, dtype=torch.long)
            checks.check_batch(logits, labels, n, board=n == 16)
            for bad in (labels.unsqueeze(-1), labels.float(), labels - 1, labels + n, labels[:0]):
                with self.assertRaises(ValueError):
                    checks.check_batch(logits, bad, n, board=n == 16)
            for value in (float("nan"), float("inf")):
                with self.assertRaises(ValueError):
                    checks.check_batch(logits + value, labels, n, board=n == 16)
                with self.assertRaises(ValueError):
                    checks.check_loss(torch.tensor(value))

    def test_failed_export_preserves_previous_pair(self):
        original = self.root / "best.pth"
        original.write_bytes(b"prior")
        onnx = self.root / "model.onnx"
        onnx.write_bytes(b"prior model")
        with self.assertRaises(ValueError), checks.staged_outputs(self.root) as stage:
            (stage / original.name).write_bytes(b"candidate")
            (stage / onnx.name).write_bytes(b"")
        with self.assertRaises(RuntimeError), checks.staged_outputs(self.root) as stage:
            (stage / original.name).write_bytes(b"candidate")
            raise RuntimeError("export failed")
        self.assertEqual(original.read_bytes(), b"prior")
        self.assertEqual(onnx.read_bytes(), b"prior model")
        with checks.staged_outputs(self.root) as stage:
            (stage / original.name).write_bytes(b"new")
        self.assertEqual(original.read_bytes(), b"new")

    def test_publication_failure_restores_earlier_files(self):
        import os
        replace = os.replace
        attempts = []

        def fail_second(src, dest):
            attempts.append(dest)
            if len(attempts) == 2:
                raise PermissionError("locked")
            replace(src, dest)

        files = [self.root / "checkpoint.pth", self.root / "model.onnx"]
        for path in files:
            path.write_bytes(b"previous")
        with patch.object(checks.os, "replace", side_effect=fail_second):
            with self.assertRaises(PermissionError), checks.staged_outputs(self.root) as stage:
                for path in files:
                    (stage / path.name).write_bytes(b"new")
        self.assertEqual([path.read_bytes() for path in files], [b"previous", b"previous"])

    def test_bad_weights_never_saved(self):
        model = torch.nn.Linear(2, 2)
        with torch.no_grad():
            model.weight[0, 0] = float("nan")
        dest = self.root / "new.pth"
        with self.assertRaises(ValueError):
            checks.save_checkpoint(model, dest)
        self.assertFalse(dest.exists())

    def test_onnx_nan_rejected(self):
        loader = [(torch.ones((2, 3, 64, 64)), torch.zeros(2, dtype=torch.long))]
        with patch.object(checks.ort, "InferenceSession") as session:
            session.return_value.run.return_value = [np.full((2, 14), np.nan, np.float32)]
            with self.assertRaises(ValueError):
                checks.exported_predictions("test.onnx", loader, 14)


@unittest.skipUnless(find_spec("timm") and find_spec("matplotlib"), "training extras required")
class TrainingScripts(unittest.TestCase):
    def test_partial_boards_never_get_credit(self):
        from recognition.train_patch_classifier import board_matches
        cells = {}
        for count in (0, 1, 20, 40):
            cells = {(b, r, c): True for b in range(1, count + 1)
                     for r in range(10) for c in range(9)}
            if count < 40:
                with self.assertRaises(ValueError):
                    board_matches(cells, 40)
            if count:
                cells[1, 2, 3] = False
                self.assertEqual(board_matches(cells, count), (count - 1, count))
        del cells[2, 0, 0]
        with self.assertRaises(ValueError):
            board_matches(cells, 40)

    def test_incomplete_classifier_validation(self):
        from recognition.train_piece_classifier_14cls import RealPieceValDataset, extract_crops_from_boards
        from recognition.train_patch_classifier import RealBoardPatchValDataset
        with self.assertRaises(ValueError):
            RealPieceValDataset([])
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                extract_crops_from_boards(None, folder, range(31, 41))
            with self.assertRaises(FileNotFoundError):
                RealBoardPatchValDataset(None, folder)

    def test_export_scores_not_selection_or_constant_baseline(self):
        from recognition import train_swinv2 as swin
        labels = np.array([data.CHAR_TO_IDX[c] for row in data.STANDARD_OPENING for c in row])
        dataset = Mock(gt_labels=labels)
        dataset.__len__ = Mock(return_value=40)
        source = np.tile(labels, (40, 1))
        baseline, candidate = source.copy(), source.copy()
        baseline[0, 0] = 0
        candidate[:2, 0] = 0
        with patch.object(checks, "exported_predictions", return_value=candidate):
            report, cm = swin.evaluate_export(__file__, Mock(dataset=dataset), baseline, {}, 100, 100)
        self.assertEqual(cm.sum(), 3600)
        self.assertEqual(report["selection_full_board_match_pct"], 100)
        self.assertEqual(report["final_full_board_100pct_match_pct"], 95)
        self.assertEqual(report["baseline_full_board_match_pct"], 97.5)
        self.assertEqual(report["baseline_nano"]["per_class_accuracy"]["black_rook"]["correct"], 79)
        self.assertIsNone(report["per_class_accuracy"]["other"]["accuracy_pct"])
        json.dumps(report, allow_nan=False)
        for bad in (source[:0], source[:39], source[:, :89], source * np.nan, source + 16):
            with self.assertRaises(ValueError):
                swin.score_openings(bad, source)
