"""Camera diagnostics with synthetic frames, a scripted clock and no devices."""
from contextlib import ExitStack
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from localization.live_vision import CameraFrame
from tools import vision_debug as debug


class CameraDiagnostics(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.directory = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.frame = np.full((48, 64, 3), 100, np.uint8)

    def test_manifest_retires_unavailable_images(self):
        debug.save(self.directory, 'latest', self.frame, {}, self.frame, self.frame)
        debug.save(self.directory, 'latest', self.frame, {'snapshot': None})
        info = json.loads((self.directory / 'latest.json').read_text(encoding='utf8'))
        self.assertEqual(info['attachments'], dict(raw='latest_raw.png', canonical=None, preview=None))
        for key in ('preview', 'canonical'):
            image = cv2.imread(str(self.directory / f'latest_{key}.png'))
            self.assertFalse(np.array_equal(image, self.frame))

    def stalled_camera(self, headless):
        clock = Mock()
        clock.now = 20.
        clock.monotonic.side_effect = lambda: clock.now
        camera = Mock(error=None)
        camera.start.return_value = camera
        packet = CameraFrame(1, 20.1, self.frame)

        def read():
            clock.now += .1
            if clock.now > 24:
                self.fail('No camera timeout')
            return packet

        camera.read.side_effect = read
        hands = Mock(error=None)
        hands.start.return_value = hands
        hands.read.return_value = None
        adapter = Mock(error=None)
        adapter.gate.state = 'WAITING'
        adapter.gate.reason = 'Waiting'
        adapter.process_packet.return_value = adapter.get_snapshot.return_value = None
        for name, value in dict(time=clock, LatestCamera=Mock(return_value=camera),
                                LatestHands=Mock(return_value=hands), HandCheck=Mock(),
                                ChessRecognizer=Mock(), ONNXVisionAdapter=Mock(return_value=adapter),
                                load_font=Mock(), render=Mock(return_value=self.frame)).items():
            self.stack.enter_context(patch.object(debug, name, value))
        for name in ('imshow', 'destroyAllWindows'):
            self.stack.enter_context(patch.object(cv2, name))
        keys = self.stack.enter_context(patch.object(cv2, 'waitKey', side_effect=[-1, ord('q')]))
        args = ['--camera', '0', '--hand-model', 'mock.task', '--output-dir', str(self.directory)]
        if headless:
            with self.assertRaisesRegex(RuntimeError, 'Camera stream lost'):
                debug.main(args + ['--headless'])
            keys.assert_not_called()
            self.assertAlmostEqual(clock.now, 22.1, delta=.11)
            self.assertIsNone(adapter.process_packet.call_args.args[0])
            info = json.loads((self.directory / 'latest.json').read_text(encoding='utf8'))
            self.assertIsNone(info['snapshot'])
            self.assertFalse(any(info['attachments'].values()))
        else:
            self.assertEqual(debug.main(args), 0)
            self.assertEqual(keys.call_count, 2)
        self.assertEqual(sum(c.args[0] is not None for c in adapter.process_packet.call_args_list), 1)
        camera.close.assert_called_once()
        hands.close.assert_called_once()

    def test_duplicate_pumps_keyboard(self):
        self.stalled_camera(False)

    def test_duplicate_expires_and_stops(self):
        self.stalled_camera(True)

    def test_legacy_read_failure_cannot_reuse_old_frame(self):
        with patch.dict(os.environ), patch.dict(sys.modules, ultralytics=SimpleNamespace(YOLO=Mock())):
            legacy = importlib.import_module('localization.find_chess_new')
        with patch.object(cv2, 'VideoCapture') as capture:
            cap = capture.return_value
            cap.isOpened.return_value = False
            with self.assertRaises(RuntimeError):
                legacy.VideoStream()
            cap.release.assert_called_once()
            cap.isOpened.return_value = True
            cap.read.side_effect = [(True, self.frame), (False, None)]
            with patch.object(legacy, 'time') as clock:
                clock.monotonic.return_value = 0.
                stream = legacy.VideoStream()
                self.assertIs(stream.read(), self.frame)
                clock.monotonic.return_value = 1.
                with self.assertRaises(RuntimeError):
                    stream.read()
                stream.update()
                with self.assertRaises(RuntimeError):
                    stream.read()
                stream.stop()
