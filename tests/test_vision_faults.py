"""Fault injection against production adapter and orchestrator; no devices."""
import copy
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures.thread import BrokenThreadPool
import threading
import time
import unittest
from unittest.mock import Mock, patch
import cv2
import numpy as np
from game.board import ChessBoard
from localization.live_vision import CameraFrame,HandObservation
from localization.vision_contract import board_to_grid,moved_grid,grid_to_tensor
from localization.offset_measurement import VisionCalibration
from localization.camera_geometry import ImageGeometry
from localization.onnx_vision_adapter import ONNXVisionAdapter
from localization.simulation import FakeCamera,FakeRecognizer,FakeRobot,FirstLegalAI,wait_until


class Clock:
    def __init__(self):self.value=10.
    def __call__(self):return self.value


class TestVisionStartup(unittest.TestCase):
    def test_cancel_during_camera_start_skips_vision(self):
        from main import ChessRobotOrchestrator
        camera, vision = Mock(), Mock(ready_event=threading.Event())
        app = ChessRobotOrchestrator(camera=camera, vision=vision, headless=True)
        camera.start.side_effect = app.stop_event.set
        app.run()
        vision.run.assert_not_called()
        camera.close.assert_called_once()
        self.assertIsNone(app.error)

    def test_cancel_before_camera_worker_runs_never_opens_device(self):
        from main import ChessRobotOrchestrator
        app = ChessRobotOrchestrator(vision=Mock(ready_event=threading.Event()), headless=True)
        self.addCleanup(app.shutdown)
        # The UI may signal stop before it gets to closing the camera.
        app.stop_event.set()
        with patch('cv2.VideoCapture') as capture:
            app.vs._read()
        capture.assert_not_called()

    def test_cancel_during_open_releases_handle_without_reading(self):
        from main import ChessRobotOrchestrator
        app = ChessRobotOrchestrator(vision=Mock(ready_event=threading.Event()), headless=True)
        self.addCleanup(app.shutdown)
        handle = Mock()
        def opening(*args):
            app.stop_event.set()
            return handle
        with patch('cv2.VideoCapture', side_effect=opening):
            app.vs._read()
        handle.set.assert_not_called()
        handle.read.assert_not_called()
        handle.release.assert_called_once()

    def test_stop_and_ready_together_do_not_synchronize_game(self):
        from main import ChessRobotOrchestrator
        vision = Mock()
        app = ChessRobotOrchestrator(camera=Mock(), vision=vision, arm=Mock(),
                                     observation_only=False, headless=True)
        def stop_and_signal_ready(timeout):
            app.stop_event.set()
            return True
        vision.ready_event.wait.side_effect = stop_and_signal_ready
        with patch.object(app, 'start_vision'):
            app.run()
        vision.session.synchronize_game.assert_not_called()
        self.assertIsNone(app.error)

    def test_startup_failure_preserves_diagnostic_and_cleanup_errors(self):
        from main import ChessRobotOrchestrator
        camera, arm, vision = Mock(), Mock(), Mock(ready_event=threading.Event())
        vision.run.side_effect = RuntimeError('classifier failed')
        arm.request_stop.side_effect = RuntimeError('stop failed')
        camera.close.side_effect = RuntimeError('release failed')
        app = ChessRobotOrchestrator(camera=camera, vision=vision, arm=arm, headless=True)
        app.run()
        self.assertIn('classifier failed', app.error)
        self.assertIn('stop failed', app.error)
        self.assertIn('release failed', app.error)
        self.assertNotIn('timed out', app.error)

    def test_camera_open_failure_reaches_orchestrator(self):
        from main import ChessRobotOrchestrator
        vision = ONNXVisionAdapter(Mock(), require_hand_check=False, headless=True)
        app = ChessRobotOrchestrator(vision=vision, headless=True, camera_index=7)
        with patch('cv2.VideoCapture') as capture:
            capture.return_value.isOpened.return_value = False
            app.run()
        self.assertEqual(app.error, 'Camera 7 cannot open')
        capture.return_value.release.assert_called_once()

    def test_thread_launch_error_is_not_hidden_by_join(self):
        from main import ChessRobotOrchestrator
        app = ChessRobotOrchestrator(camera=Mock(), vision=Mock(), headless=True)
        with patch.object(threading.Thread, 'start', side_effect=RuntimeError('launch failed')):
            app.run()
        self.assertEqual(app.error, 'launch failed')
        app.vs.close.assert_called_once()

    def test_initialization_timeout_requires_expired_deadline(self):
        from main import ChessRobotOrchestrator
        app = ChessRobotOrchestrator(camera=Mock(), vision=Mock(ready_event=threading.Event()),
                                     headless=True)
        with patch.object(app, 'start_vision'), patch('main.time') as clock:
            clock.monotonic.side_effect = [10., 190.]
            app.run()
        self.assertEqual(app.error, 'Vision initialization timed out')


class TestCameraProgress(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.vision = ONNXVisionAdapter(Mock(), clock=self.clock)
        self.addCleanup(self.vision.close)
        self.packet = CameraFrame(1, 10., np.ones((64, 360, 3), np.uint8))
        self.stream = Mock(stopped=False, error=None)

    def frames(self, steps):
        sequence = iter(steps)
        def read():
            self.clock.value, packet = next(sequence)
            return packet
        self.stream.read.side_effect = read

    def test_frozen_or_missing_frame_still_polls_monitor_keys(self):
        self.frames([(10., self.packet), (10.7, self.packet), (10.8, None)])
        with patch.object(cv2, 'imshow') as show, patch.object(cv2, 'waitKey', side_effect=[-1,-1,27]) as key:
            self.vision.run(self.stream)
        self.assertEqual(key.call_count, 3)
        self.assertEqual(show.call_count, 2)  # frame and one stall warning
        self.assertIsNone(self.vision.error)
        self.assertFalse(self.vision.ready_event.is_set())

    def test_frozen_cache_cannot_reset_stream_timeout(self):
        self.vision.headless = True
        stale = CameraFrame(2, 10., self.packet.image)
        self.frames([(10., self.packet), (11., None), (11.7, self.packet), (12.1, stale)])
        with patch.object(cv2, 'waitKey') as key, self.assertRaisesRegex(RuntimeError, 'Camera stream lost'):
            self.vision.run(self.stream)
        key.assert_not_called()
        self.assertIsNone(self.vision.get_snapshot())
        self.assertTrue(self.vision.stopped)

    def test_new_frame_resets_frozen_timer_and_restores_callback(self):
        self.vision.ui_callback = Mock()
        recovered = CameraFrame(2, 17.3, self.packet.image)
        self.frames([(10., None), (15., None), (15.5, CameraFrame(1, 15.5, self.packet.image)),
                     (16.2, None), (17.3, recovered),
                     (17.6, None), (19.4, None)])
        with patch.object(cv2, 'waitKey') as key, self.assertRaisesRegex(RuntimeError, 'Camera stream lost'):
            self.vision.run(self.stream)
        key.assert_not_called()
        self.assertEqual(self.stream.read.call_count, 7)
        self.assertEqual(self.vision.ui_callback.call_count, 3)
        np.testing.assert_array_equal(self.vision.ui_callback.call_args.args[0], recovered.image)


class TestAsynchronousSafety(unittest.TestCase):
    def blocked(self):
        self.camera=FakeCamera(board_to_grid(ChessBoard().snapshot()));self.rec=FakeRecognizer(self.camera)
        self.clock=Clock();self.entered=threading.Event();self.release=threading.Event()
        original=self.rec.classify_board
        def classify(image):
            self.entered.set();self.release.wait(3);return original(image)
        self.rec.classify_board=classify
        self.adapter=ONNXVisionAdapter(self.rec,clock=self.clock,headless=True)
        self.adapter.gate.settle_seconds=0
        self.addCleanup(self.adapter.close);self.addCleanup(self.release.set)
        self.adapter.process_frame(CameraFrame(1,10,self.camera.image.copy()),motion_reason='')
        self.assertTrue(self.entered.wait(1))

    def test_repeated_physical_frame_cannot_finish_a_stability_window(self):
        self.blocked()
        for _ in range(20):self.adapter.process_frame(CameraFrame(1,10,self.camera.image.copy()),motion_reason='')
        self.assertIsNone(self.adapter.get_snapshot());self.assertFalse(self.adapter.ready_event.is_set())

    def test_inflight_result_cannot_reactivate_after_motion_epoch(self):
        self.blocked();self.clock.value=10.1
        self.adapter.process_frame(CameraFrame(2,10.1,self.camera.image.copy()),motion_reason='hand')
        self.release.set();self.assertTrue(wait_until(lambda:self.adapter._pending[0].done(),1))
        self.clock.value=10.2
        self.adapter.process_frame(CameraFrame(3,10.2,self.camera.image.copy()),motion_reason='')
        self.assertIsNone(self.adapter.get_snapshot());self.assertTrue(self.adapter.move_queue.empty())
        self.assertIsNone(self.adapter.last_stable_grid)

    def test_timeout_clears_observations_and_reports_failure(self):
        self.blocked();self.clock.value=16
        self.adapter.process_frame(CameraFrame(2,16,self.camera.image.copy()),motion_reason='')
        self.assertEqual(self.adapter.error,'Classifier timed out')
        self.assertIsNone(self.adapter.get_snapshot())

    def test_inference_exception_does_not_publish_a_board(self):
        self.blocked();self.release.set()
        self.assertTrue(wait_until(lambda:self.adapter._pending[0].done(),1))
        failed=Future();failed.set_exception(RuntimeError('bad ONNX output'))
        old=self.adapter._pending
        self.adapter._pending=(failed,*old[1:]);self.clock.value=10.2
        self.adapter.process_frame(CameraFrame(2,10.2,self.camera.image.copy()),motion_reason='')
        self.assertIn('bad ONNX',self.adapter.error);self.assertIsNone(self.adapter.get_snapshot())

    def test_close_during_submit_is_treated_as_cancellation_without_delay(self):
        from main import ChessRobotOrchestrator
        board=ChessBoard()
        camera=FakeCamera(board_to_grid(board.snapshot()))
        cal=VisionCalibration(calibrated=True,calibration_id='SIMULATION-ONLY')
        vision=ONNXVisionAdapter(FakeRecognizer(camera),calibration=cal,headless=True)
        vision.gate.settle_seconds=0
        robot=FakeRobot(camera)
        app=ChessRobotOrchestrator(arm=robot,camera=camera,vision=vision,board=board,
                                   calibration=cal,headless=True,observation_only=True)
        self.addCleanup(app.shutdown)
        entered,release=threading.Event(),threading.Event()
        self.addCleanup(release.set)
        original_submit=vision.executor.submit
        def synced_submit(*args,**kwargs):
            entered.set()
            self.assertTrue(release.wait(2))
            return original_submit(*args,**kwargs)
        vision.executor.submit=synced_submit
        app.start_vision()
        self.assertTrue(entered.wait(2))
        stop_done=threading.Event()
        def stop_vision():
            app.stop_event.set()
            robot.request_stop()
            vision.stopped=True
            vision.close()
            stop_done.set()
        stopper=threading.Thread(target=stop_vision)
        stopper.start()
        self.assertTrue(stop_done.wait(1),'close() must not block waiting for submit')
        stopper.join(1)
        release.set()
        app.vision_thread.join(2)
        self.assertFalse(app.vision_thread.is_alive())
        self.assertIsNone(vision.error)
        self.assertIsNone(app.error)
        self.assertEqual(vision.session.reason,'Vision closed')
        self.assertTrue(vision.move_queue.empty())
        self.assertTrue(app.stop_event.is_set())
        self.assertTrue(robot.stopped)

    def test_unowned_or_non_stop_submit_errors_are_not_swallowed(self):
        camera=FakeCamera(board_to_grid(ChessBoard().snapshot()))
        frame=CameraFrame(1,10.,camera.image.copy())

        # Case 1: Executor shut down directly without calling adapter.close()
        adapter1=ONNXVisionAdapter(FakeRecognizer(camera),clock=Clock(),headless=True)
        adapter1.gate.settle_seconds=0
        self.addCleanup(adapter1.close)
        adapter1.executor.shutdown(wait=False,cancel_futures=True)
        with self.assertRaisesRegex(RuntimeError,'cannot schedule new futures after shutdown'):
            adapter1.process_frame(frame,motion_reason='')

        # Case 2: External executor shut down even after adapter.close()
        ext_pool=ThreadPoolExecutor(max_workers=1)
        self.addCleanup(ext_pool.shutdown,wait=False,cancel_futures=True)
        adapter2=ONNXVisionAdapter(FakeRecognizer(camera),clock=Clock(),executor=ext_pool,headless=True)
        adapter2.gate.settle_seconds=0
        entered,release=threading.Event(),threading.Event()
        self.addCleanup(release.set)
        original_submit=ext_pool.submit
        def synced_submit(*args,**kwargs):
            entered.set()
            self.assertTrue(release.wait(2))
            return original_submit(*args,**kwargs)
        ext_pool.submit=synced_submit
        result_box=[]
        def run_frame():
            try:adapter2.process_frame(frame,motion_reason='')
            except BaseException as exc:result_box.append(exc)
        worker=threading.Thread(target=run_frame)
        worker.start()
        self.assertTrue(entered.wait(2))
        adapter2.close()
        ext_pool.shutdown(wait=False,cancel_futures=True)
        release.set()
        worker.join(2)
        self.assertEqual(len(result_box),1)
        self.assertIs(type(result_box[0]),RuntimeError)
        self.assertIn('cannot schedule new futures after shutdown',str(result_box[0]))

        # Case 3: Other RuntimeError / BrokenThreadPool during close() is preserved
        for exc_factory in (lambda:RuntimeError('unexpected submit error'),
                            lambda:BrokenThreadPool('worker crashed')):
            with self.subTest(exc=exc_factory()):
                adapter3=ONNXVisionAdapter(FakeRecognizer(camera),clock=Clock(),headless=True)
                adapter3.gate.settle_seconds=0
                self.addCleanup(adapter3.close)
                entered3,release3=threading.Event(),threading.Event()
                self.addCleanup(release3.set)
                def failing_submit(*args,**kwargs):
                    entered3.set()
                    self.assertTrue(release3.wait(2))
                    raise exc_factory()
                adapter3.executor.submit=failing_submit
                errors=[]
                def run_frame3():
                    try:adapter3.process_frame(frame,motion_reason='')
                    except BaseException as exc:errors.append(exc)
                t3=threading.Thread(target=run_frame3)
                t3.start()
                self.assertTrue(entered3.wait(2))
                adapter3.close()
                release3.set()
                t3.join(2)
                self.assertEqual(len(errors),1)
                self.assertIsInstance(errors[0],RuntimeError)

    def test_static_hand_check_expiry_and_disconnect_clear_freshness(self):
        camera=FakeCamera(board_to_grid(ChessBoard().snapshot()));clock=Clock()
        adapter=ONNXVisionAdapter(FakeRecognizer(camera),clock=clock,headless=True,require_hand_check=True)
        self.addCleanup(adapter.close)
        packet=CameraFrame(1,10,camera.image.copy())
        adapter.process_frame(packet,hand_record=HandObservation(1,9,9,0,0),motion_reason='')
        self.assertFalse(adapter.ready_event.is_set())
        adapter.process_packet(None)
        self.assertIsNone(adapter.get_snapshot())


class TestMotionGuard(unittest.TestCase):
    def test_motion_suppresses_inference_but_latches_sensor_faults(self):
        camera = FakeCamera(board_to_grid(ChessBoard().snapshot()))
        frame = CameraFrame(1, 10., camera.image)
        good = HandObservation(1, 10., 10., 0, 0.)
        for packet, hand in [
                (None, good), (CameraFrame(1, 9., camera.image), good), (frame, None),
                (frame, HandObservation(1, 9., 9., 0, 0.)),
                (frame, HandObservation(1, 10., 10., 1, 0.))]:
            with self.subTest(missing=packet is None, hand=hand):
                vision = ONNXVisionAdapter(FakeRecognizer(camera), clock=Clock(),
                                           headless=True, require_hand_check=True)
                self.addCleanup(vision.close)
                vision.session.mode = 'MOVING'
                vision.session.action = {'token': 'test'}
                vision.process_packet(frame, hand_record=good)
                self.assertIsNone(vision.error)
                with self.assertRaises(RuntimeError):
                    vision.process_packet(packet, hand_record=hand)
                self.assertEqual(vision.session.mode, 'STOPPED')
                self.assertIsNone(vision.session.action)
                with self.assertRaises(ValueError):
                    vision.finish_action('test')

    def test_placeholder_never_qualifies_as_measured(self):
        for name in ('unverified-config-dimensions', 'EXAMPLE-UNVERIFIED-COPY-AND-MEASURE', ' ', None):
            with self.assertRaises(ValueError):
                VisionCalibration(calibrated=True, calibration_id=name)


class TestActionFailures(unittest.TestCase):
    def test_stop_after_pickup_plan_prevents_motor_command(self):
        app,camera,robot=self.setup_app()
        prepare=app.vision.prepare_action
        def stopped_plan(*args,**kwargs):
            plan=prepare(*args,**kwargs);app.stop_event.set();return plan
        app.vision.prepare_action=stopped_plan
        self.assertFalse(app._robot_move());self.assertEqual(robot.commands,[])
        self.assertTrue(robot.stopped)

    def test_camera_termination_requests_stop_during_inflight_action(self):
        app,camera,robot=self.setup_app()
        entered,release=threading.Event(),threading.Event()
        def blocking(*args,**kwargs):
            robot.commands.append({'inflight':True});entered.set();release.wait(3)
            return False
        def stop():robot.stopped=True;release.set()
        robot.pick_and_place=blocking;robot.request_stop=stop
        thread=threading.Thread(target=app._robot_move);thread.start()
        self.assertTrue(entered.wait(2))
        before=app.board.snapshot();camera.close()
        thread.join(2)
        self.assertFalse(thread.is_alive());self.assertTrue(robot.stopped)
        self.assertEqual(app.board.snapshot(),before);self.assertEqual(len(robot.commands),1)

    def setup_app(self,verified=True):
        from main import ChessRobotOrchestrator
        board=ChessBoard();board.red_turn=False
        camera=FakeCamera(board_to_grid(board.snapshot()))
        cal=VisionCalibration(calibrated=verified,calibration_id='SIMULATION-ONLY')
        vision=ONNXVisionAdapter(FakeRecognizer(camera),calibration=cal,headless=True,allow_control=True)
        robot=FakeRobot(camera)
        app=ChessRobotOrchestrator(arm=robot,camera=camera,vision=vision,board=board,ai=FirstLegalAI(board),
            calibration=cal,headless=True,observation_only=False,pickup_timeout=.6,verification_timeout=.6)
        self.addCleanup(app.shutdown);app.start_vision();self.assertTrue(vision.ready_event.wait(3))
        vision.session.synchronize_game(board)
        return app,camera,robot

    def test_camera_freeze_prevents_any_robot_command(self):
        app,camera,robot=self.setup_app();camera.freeze=True
        self.assertFalse(app._robot_move());self.assertEqual(robot.commands,[])
        self.assertTrue(app.stop_event.is_set())

    def test_unverified_physical_calibration_prevents_any_robot_command(self):
        app,camera,robot=self.setup_app(verified=False)
        self.assertFalse(app._robot_move());self.assertEqual(robot.commands,[])

    def test_illegal_ai_result_never_issues_a_command(self):
        app,camera,robot=self.setup_app()
        app.ai.get_best_move=lambda:'0009'
        self.assertFalse(app._robot_move());self.assertEqual(robot.commands,[])

    def test_stopping_vision_unblocks_pickup_and_prevents_actions(self):
        app,camera,robot=self.setup_app();camera.freeze=True
        thread=threading.Thread(target=app._robot_move);thread.start()
        self.assertTrue(wait_until(lambda:bool(app.vision.session.offset_request),.5))
        app.vision.close();thread.join(1)
        self.assertFalse(thread.is_alive());self.assertEqual(robot.commands,[])

    def test_capture_measures_both_pieces_and_commits_expected_full_board(self):
        from main import ChessRobotOrchestrator
        board=ChessBoard();grid=[['.']*9 for _ in range(10)]
        grid[0][4]='k';grid[9][3]='K';grid[3][0]='r';grid[5][0]='P'
        board.load_vision_grid(grid,False)
        camera=FakeCamera(grid,{'a3':(3,-2),'a5':(-2,2)})
        cal=VisionCalibration(calibrated=True,calibration_id='SIMULATION-ONLY')
        vision=ONNXVisionAdapter(FakeRecognizer(camera),calibration=cal,headless=True,allow_control=True)
        robot=FakeRobot(camera)
        ai=type('AI',(),{'get_best_move':lambda self:'0305'})()
        app=ChessRobotOrchestrator(arm=robot,camera=camera,vision=vision,board=board,ai=ai,calibration=cal,
                                  observation_only=False,headless=True,pickup_timeout=3,verification_timeout=4)
        self.addCleanup(app.shutdown);app.start_vision();self.assertTrue(vision.ready_event.wait(3))
        vision.session.synchronize_game(board)
        self.assertTrue(app._robot_move(),app.error)
        self.assertEqual(len(robot.commands),1)
        self.assertIn('target_offset',robot.commands[0]);self.assertGreater(robot.commands[0]['target_offset'][0],1.)
        self.assertEqual(sum(ch!='.' for row in camera.grid for ch in row),3)
        self.assertEqual(board_to_grid(board.snapshot()),camera.grid)


class TestCameraGeometry(unittest.TestCase):
    def test_piece_height_parallax_inverse_is_position_dependent(self):
        cal=VisionCalibration(camera_height_mm=800.,piece_height_mm=12.,camera_center_board_mm=(138.,153.5))
        nominal=cal.nominal(2,6)
        physical=(nominal-[50,50])*[276/350,307/400]+[2.,-3.]
        camera=np.array([138.,153.5]);projected=camera+(physical-camera)/(1-12/800)
        detected=projected*[350/276,400/307]+[50,50]
        board,robot=cal.offset_from_detection(nominal,detected)
        np.testing.assert_allclose(board,[2.,-3.],atol=1e-8)
        np.testing.assert_allclose(robot,[-2.,-3.],atol=1e-8)
        zero,_=cal.offset_from_detection(nominal,cal.surface_nominal(2,6))
        np.testing.assert_allclose(zero,[0.,0.],atol=1e-8)

    def test_partial_height_calibration_is_not_silently_assumed(self):
        with self.assertRaises(ValueError):VisionCalibration(camera_height_mm=800.)

    def calibration(self,distortion):
        return VisionCalibration(camera_matrix=((400.,0,225.),(0,400.,250.),(0,0,1)),
                                 distortion=distortion,image_size=(450,500))

    def test_zero_distortion_preserves_image_and_normalized_hand_regions(self):
        cal=self.calibration((0,0,0,0,0));geometry=ImageGeometry(cal)
        image=np.random.default_rng(3).integers(0,255,(500,450,3),dtype=np.uint8)
        np.testing.assert_array_equal(geometry.apply(image),image)
        record=HandObservation(1,10,10,1,0,(((.1,.2),(.3,.4),(.5,.6)),))
        transformed=geometry.hands(record,image.shape)
        np.testing.assert_allclose(transformed.regions,record.regions,atol=1e-7)
        self.assertEqual(transformed.frame_id,record.frame_id)

    def test_distorted_landmarks_map_to_correct_undistorted_points(self):
        cal=self.calibration((.1,-.03,0,0,0));k=np.array(cal.camera_matrix);d=np.array(cal.distortion)
        points=np.float32([[-.3,-.2,1],[.2,.25,1],[0,0,1]])
        projected,_=cv2.projectPoints(points,np.zeros(3),np.zeros(3),k,d)
        regions=tuple(map(tuple,projected.reshape(-1,2)/[450,500]))
        record=HandObservation(1,10,10,1,0,(regions,))
        corrected=ImageGeometry(cal).hands(record,(500,450,3))
        expected=(points[:,:2]*[400,400]+[225,250])/[450,500]
        np.testing.assert_allclose(corrected.regions[0],expected,atol=1e-5)

    def test_wrong_resolution_and_partial_intrinsics_fail_closed(self):
        geometry=ImageGeometry(self.calibration((0,0,0,0,0)))
        with self.assertRaises(ValueError):geometry.apply(np.zeros((100,100,3),np.uint8))
        with self.assertRaises(ValueError):VisionCalibration(camera_matrix=((1,0,0),(0,1,0),(0,0,1)))


if __name__=='__main__':unittest.main()
