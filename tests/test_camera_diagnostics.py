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

    def check_reset(self, during_stall=False, recover=False):
        camera = Mock(error=None)
        camera.start.return_value = camera
        first = CameraFrame(1, 20., self.frame)
        second = CameraFrame(2, 20., self.frame)
        frames = [first, second, second] if recover else [first, first]
        if during_stall:
            frames.insert(1, first)
        camera.read.side_effect = frames
        hands = Mock(error=None)
        hands.start.return_value = hands
        hands.read.return_value = None
        adapter = Mock(error=None)
        adapter.gate.state = 'CONFIRMED_STABLE'
        adapter.gate.reason = 'trusted'
        adapter.last_published_packet = first
        adapter.get_snapshot.side_effect = [dict(frame_id=1, stable=True, matrix=np.eye(3)), None]
        adapter.process_packet.side_effect = [SimpleNamespace(event_id=1, move_str='old move'), None]
        clock = Mock()
        clock.monotonic.return_value = 20.
        render = Mock(return_value=self.frame)
        for name, value in dict(time=clock, LatestCamera=Mock(return_value=camera),
                                LatestHands=Mock(return_value=hands), HandCheck=Mock(),
                                ChessRecognizer=Mock(), ONNXVisionAdapter=Mock(return_value=adapter),
                                load_font=Mock(), render=render).items():
            self.stack.enter_context(patch.object(debug, name, value))
        for name in ('imshow', 'destroyAllWindows'):
            self.stack.enter_context(patch.object(cv2, name))
        keys = ([-1] if during_stall else []) + [ord('r')] + ([-1] if recover else []) + [ord('q')]
        self.stack.enter_context(patch.object(cv2, 'waitKey', side_effect=keys))

        def reset():
            adapter.gate.state = 'SETTLING'
            adapter.gate.reason = 'Waiting'
        adapter.reset_baseline.side_effect = reset
        debug.save(self.directory, 'latest', self.frame, {}, self.frame, self.frame)
        args = ['--camera', '0', '--hand-model', 'mock.task', '--output-dir', str(self.directory)]
        self.assertEqual(debug.main(args), 0)
        adapter.reset_baseline.assert_called_once()
        info = json.loads((self.directory / 'latest.json').read_text(encoding='utf8'))
        self.assertEqual(info['state'], 'SETTLING')
        self.assertFalse(info['control_ready'])
        self.assertIsNone(info['snapshot'])
        if recover:
            self.assertEqual(info['frame_id'], 2)
            self.assertEqual(info['attachments']['raw'], 'latest_raw.png')
            self.assertIsNone(info['attachments']['canonical'])
            self.assertNotEqual(render.call_args.args[4], 'old move')
        else:
            self.assertIsNone(info['frame_id'])
            self.assertFalse(any(info['attachments'].values()))

    def test_reset_wins_over_periodic_save_and_immediate_exit(self):
        self.check_reset()

    def test_reset_during_duplicate_frame_retires_previous_snapshot(self):
        self.check_reset(during_stall=True)

    def test_reset_publishes_the_next_observation_immediately(self):
        self.check_reset(recover=True)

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
