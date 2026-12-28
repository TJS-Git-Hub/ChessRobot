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

from localization.live_vision import CameraFrame, HandObservation, LiveGate
from localization.onnx_vision_adapter import ONNXVisionAdapter
from localization.vision_contract import board_to_grid
from game.board import ChessBoard
from tools import vision_debug as debug, vision_live as live


class CameraDiagnostics(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.directory = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.frame = np.full((48, 64, 3), 100, np.uint8)

    def test_latest_snapshot_keeps_previous_group_on_write_or_publish_failure(self):
        from recognition import image_output
        debug.save(self.directory, 'latest', self.frame, {'id': 1}, self.frame, self.frame)
        snapshot = lambda: {p.name: p.read_bytes() for p in self.directory.iterdir()}
        original = snapshot()
        write = cv2.imwrite
        replace = image_output.os.replace

        def fail_publish(src, dest):
            if dest.name == 'latest.json' and not src.name.endswith('.previous'):
                raise OSError('test publication failure')
            replace(src, dest)

        def fail_second(path, pixels):
            return False if path.endswith('_canonical.png') else write(path, pixels)

        for failure in (patch.object(cv2, 'imwrite', side_effect=fail_second),
                        patch.object(image_output.json, 'dump', side_effect=OSError('test write failure')),
                        patch.object(image_output.os, 'replace', side_effect=fail_publish)):
            with failure, self.assertRaises(OSError):
                new = self.frame + 1
                debug.save(self.directory, 'latest', new, {'id': 2}, new, new)
            self.assertEqual(snapshot(), original)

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
        # A duplicate is still passed to the hand guard. Only fresh frames may vote.
        self.assertGreater(hands.read.call_count, 1)
        self.assertEqual(adapter.get_snapshot.call_count, 1)
        self.assertTrue(all(c.args[0] is packet or c.args[0] is None
                            for c in adapter.process_packet.call_args_list))
        camera.close.assert_called_once()
        hands.close.assert_called_once()

    def test_unified_retires_late_hand_result_before_camera_timeout(self):
        packet = CameraFrame(1, 20., self.frame)
        camera, hands = Mock(error=None), Mock(error=None)
        camera.start.return_value, hands.start.return_value = camera, hands
        camera.read.return_value = packet
        hands.read.side_effect = [HandObservation(0, 19.98, 20., 0, 20),
                                  HandObservation(1, 20., 20.09, 1, 90)]
        clock = Mock()
        clock.monotonic.return_value = 20.
        adapter = ONNXVisionAdapter(recognizer=Mock(), clock=clock.monotonic,
                                    headless=True, require_hand_check=True)
        self.addCleanup(adapter.close)
        adapter.motion.update = Mock(return_value='')
        original = adapter.process_packet

        def process(frame, **kwargs):
            original(frame, **kwargs)
            if adapter.session.last_frame_id < 1:
                # Seed a valid observation without starting the neural worker.
                adapter.session.publish(dict(frame_id=1, captured_at=20., matrix=np.eye(3).tolist(),
                    grid_chars=board_to_grid(ChessBoard().snapshot()),
                    conf_grid=np.ones((10, 9)).tolist()), {}, 0)
                adapter.last_published_packet = packet
        adapter.process_packet = process
        render = Mock(return_value=self.frame)
        for name, value in dict(time=clock, LatestCamera=Mock(return_value=camera),
                                LatestHands=Mock(return_value=hands), HandCheck=Mock(),
                                ChessRecognizer=Mock(), ONNXVisionAdapter=Mock(return_value=adapter),
                                load_font=Mock(), render=render).items():
            self.stack.enter_context(patch.object(debug, name, value))
        for name in ('imshow', 'destroyAllWindows'):
            self.stack.enter_context(patch.object(cv2, name))

        def poll(_):
            if clock.monotonic.return_value == 20.:
                clock.monotonic.return_value = 20.09
                return -1
            info = json.loads((self.directory / 'latest.json').read_text(encoding='utf8'))
            self.assertIsNone(info['snapshot'])
            self.assertFalse(any(info['attachments'].values()))
            self.assertIn('Hand', info['reason'])
            return ord('q')

        self.stack.enter_context(patch.object(cv2, 'waitKey', poll))
        with patch.object(debug, 'save', wraps=debug.save) as save:
            debug.main(['--camera', '0', '--hand-model', 'mock.task', '--output-dir', str(self.directory)])
            self.assertTrue(save.call_args_list[0].args[3]['snapshot']['stable'])
        self.assertTrue(render.call_args.kwargs['unified'])
        adapter.motion.update.assert_called_once()
        self.assertEqual(hands.read.call_count, 2)

    def run_hd(self, keys, observations, times):
        clock = Mock()
        clock.monotonic.return_value = 20.
        clock.time.side_effect = clock.monotonic
        camera, hands = Mock(error=None, actual_size=(64,48), capture_fps=30., preview_fps=0.), Mock(error=None)
        camera.start.return_value, hands.start.return_value = camera, hands
        camera.read.return_value = CameraFrame(1, 20., self.frame)
        hands.read.side_effect = observations
        motion = SimpleNamespace(transform=np.eye(3), metrics={}, update=Mock(return_value=""))
        gate = LiveGate()
        gate.quiet_since = 19.9
        gate.state, gate.reason = "CONFIRMED_STABLE", "trusted"
        gate.output = gate.display_output = dict(frame_id=0, captured_at=19.99)
        recognizer = Mock(classifier_model_path="mock", pose_model_path="mock")
        for name, value in dict(time=clock, LatestCamera=Mock(return_value=camera),
                                LatestHands=Mock(return_value=hands), HandCheck=Mock(),
                                ChessRecognizer=Mock(return_value=recognizer), LiveGate=Mock(return_value=gate),
                                MotionCheck=Mock(return_value=motion), load_font=Mock(),
                                render=Mock(return_value=self.frame)).items():
            self.stack.enter_context(patch.object(live, name, value))
        for name in ('namedWindow', 'resizeWindow', 'imshow', 'destroyAllWindows'):
            self.stack.enter_context(patch.object(cv2, name))
        self.stack.enter_context(patch.object(cv2, 'getWindowProperty', return_value=1))
        self.stack.enter_context(patch.object(sys, 'argv', ['live', '--hand-model', 'mock.task',
                                                          '--output-dir', str(self.directory)]))
        path = self.directory / 'status.json'
        history = []

        def poll(_):
            history.append(json.loads(path.read_text(encoding='utf8')))
            clock.monotonic.return_value = times[len(history)-1]
            return keys[len(history)-1]

        self.stack.enter_context(patch.object(cv2, 'waitKey', poll))
        with patch.object(live, 'infer', side_effect=AssertionError('Repeated frame inferred')) as infer:
            live.main()
            infer.assert_not_called()
        motion.update.assert_called_once()
        self.assertTrue(history[0]['active'])
        final = json.loads(path.read_text(encoding='utf8'))
        self.assertEqual(final['state'], 'STOPPED')
        self.assertFalse(final['active'])
        self.assertIsNone(final['result'])
        return history

    def test_hd_late_hand_revokes_result_without_new_vote(self):
        clear = HandObservation(0, 19.98, 20., 0, 20)
        states = self.run_hd([-1, -1, ord('q')], [clear, clear, HandObservation(1, 20., 20.09, 1, 90)],
                             [20.05, 20.09, 20.10])
        self.assertTrue(states[1]['active'])
        self.assertEqual(states[2]['hands'], 1)
        self.assertFalse(states[2]['active'])
        self.assertIsNone(states[2]['display_result'])

    def test_hd_expired_hand_check_revokes_output_before_camera_expires(self):
        old = HandObservation(0, 19.55, 19.60, 0, 50)
        states = self.run_hd([-1, ord('q')], [old, old], [20.09, 20.10])
        self.assertFalse(states[1]['active'])
        self.assertIn("手部", states[1]['reason'])

    def test_hd_retries_busy_status_on_exit(self):
        clear = HandObservation(0, 19.98, 20., 0, 20)
        attempts = []
        publish = live.publish_snapshot

        def busy_once(pending, target):
            if target.name == 'status.json':
                attempts.append(json.loads(pending.read_text(encoding='utf8'))['state'])
                if attempts.count('STOPPED') == 1:
                    return False
            return publish(pending, target)
        with patch.object(live, 'publish_snapshot', busy_once):
            self.run_hd([ord('q')], [clear], [20.01])
        self.assertEqual(attempts.count('STOPPED'), 2)

    def test_hd_reset_is_visible_before_exit_and_before_next_tick(self):
        clear = HandObservation(0, 19.98, 20., 0, 20)
        states = self.run_hd([ord('r'), ord('q')], [clear, clear], [20.09, 20.10])
        self.assertFalse(states[1]['active'])
        self.assertIsNone(states[1]['result'])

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
        adapter.process_packet.side_effect = [SimpleNamespace(event_id=1, move_str='old move'), None, None]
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
