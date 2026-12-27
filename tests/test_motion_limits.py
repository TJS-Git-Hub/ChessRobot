import unittest
from unittest.mock import Mock, patch

import config
from control import ChessArmController, MotionError
from game.board import ChessBoard


class Recorder:
    def __init__(self):
        self.pulses = []
        self.magnets = []

    def set_pwm_us(self, channel, pulse):
        self.pulses.append((channel, pulse))

    def set_magnet(self, enabled):
        self.magnets.append(enabled)


class MotionLimits(unittest.TestCase):
    def setUp(self):
        self.hw = Recorder()
        self.arm = ChessArmController(hardware=self.hw, auto_home=False)
        self.arm._stop.wait = lambda _: False

    def test_opening_replies(self):
        board = ChessBoard()
        board.make_move('4645')
        replies = board.get_all_legal_moves(False)
        self.assertEqual(len(replies), 44)
        rejected = set()
        for move in replies:
            x, y, u, v = map(int, move)
            start, end = 'abcdefghi'[x]+str(y), 'abcdefghi'[u]+str(v)
            take = board.board[v][u] is not None
            self.hw.pulses.clear()
            self.hw.magnets.clear()
            if self.arm.can_plan(start, end, take):
                self.assertTrue((self.arm.capture if take else self.arm.pick_and_place)(start, end))
                self.assertEqual(self.hw.magnets, [True, False] * (2 if take else 1))
                self.assertTrue(self.hw.pulses)
                for ch, us in self.hw.pulses:
                    limits = config.SERVO_CONFIG[ch]
                    self.assertTrue(limits['min'] <= us <= limits['max'])
            else:
                rejected.add(start+end)
                with self.assertRaisesRegex(MotionError, 'Channel 8'):
                    (self.arm.capture if take else self.arm.pick_and_place)(start, end)
                self.assertFalse(self.hw.magnets or self.hw.pulses)
            self.assertEqual((self.arm.cur_x, self.arm.cur_y, self.arm.cur_z), self.arm.WAIT_XYZ)
        self.assertEqual(len(rejected), 19)
        self.assertNotIn('i0i1', rejected)
        self.assertIn('b0a2', rejected)

    def test_clearance_transfer_restores_only_reachable_contacts(self):
        blocked = {c+str(row) for row in (0, 1) for c in 'bcdefgh'} | {'d2', 'e2', 'f2'}
        for row in range(10):
            for col in 'abcdefghi':
                square = col + str(row)
                xyz = self.arm.board_to_physical(square)
                if square in blocked:
                    with self.assertRaises(MotionError):
                        self.arm.checked_pwm(xyz)
                else:
                    self.arm.checked_pwm(xyz)
                other = 'e5' if square != 'e5' else 'e4'
                self.assertEqual(self.arm.can_plan(square, other), square not in blocked, square)
                self.assertEqual(self.arm.can_plan(other, square, capture=True), square not in blocked, square)
        self.assertFalse(self.hw.pulses or self.hw.magnets)

    def test_retry_discards_partial_chord_and_rechecks_both_legs(self):
        arm = self.arm
        target = (*arm.board_to_physical('i0')[:2], config.SAFE_Z)
        with self.assertRaises(MotionError):
            list(arm._segment(arm.WAIT_XYZ, target, 1.2))
        via = (*arm.board_to_physical('e4')[:2], config.SAFE_Z)
        commands = arm._transfer(arm.WAIT_XYZ, target, 1.2)
        self.assertEqual(commands[-1][0], target)
        self.assertEqual(sum(p == via for p, _, _ in commands), 1)
        self.assertTrue(all(p[2] >= config.SAFE_Z for p, _, _ in commands))
        self.assertEqual(commands[0], next(arm._segment(arm.WAIT_XYZ, via, 1.2)))
        with patch.object(arm, 'checked_pwm', side_effect=lambda p: self.reject_via(p, via)):
            with self.assertRaisesRegex(MotionError, 'via blocked'):
                arm.pick_and_place('i0', 'i1')
        self.assertFalse(self.hw.pulses or self.hw.magnets)

    def reject_via(self, point, via):
        if point == via:
            raise MotionError('via blocked')
        return ChessArmController.checked_pwm(self.arm, point)

    def test_expiry_and_invalid_pulse_precede_commands(self):
        with self.assertRaisesRegex(RuntimeError, 'expired'):
            self.arm.pick_and_place('a0', 'a3', before_motion=Mock(side_effect=RuntimeError('expired')))
        with self.assertRaises(MotionError):
            self.arm.execute_move(*self.arm.board_to_physical('e0'))
        with self.assertRaises(MotionError):
            self.arm.pick_and_place('a0', 'a3', start_offset=(float('nan'), 0))
        self.assertFalse(self.hw.magnets or self.hw.pulses)

    def test_hardware_policy_filters_before_ranking(self):
        try:
            import torch
            from game.ai import ChessAI
        except ModuleNotFoundError as exc:
            if exc.name != 'torch':
                raise
            self.skipTest('PyTorch is required for the decision network')
        board = ChessBoard()
        board.make_move('4645')
        with patch('game.ai.os.path.exists', return_value=False), patch('game.ai.ChessNet') as net:
            with self.assertRaises(FileNotFoundError):
                ChessAI(board, require_weights=True)
            ai = ChessAI(board)
            ai.model_loaded = True
            logits = torch.zeros((1, 8100))
            logits[0, 90 + 18] = 4  # b0 -> a2, legal but outside pulse limits
            logits[0, 9] = 3        # a0 -> a1
            net.return_value.to.return_value.return_value = logits

            def feasible(move):
                x, y, u, v = map(int, move)
                return self.arm.can_plan('abcdefghi'[x] + str(y), 'abcdefghi'[u] + str(v),
                                         board.board[v][u] is not None)

            self.assertEqual(ai.get_best_move(), '1002')
            self.assertEqual(ai.get_best_move(candidate_filter=feasible), '0001')
            self.assertEqual(ai.get_best_move(candidate_filter=feasible, candidate_preference=lambda _: False), '0001')
            self.assertEqual(ai.get_best_move(candidate_filter=feasible, candidate_preference=lambda m: m == '0002'), '0002')
            self.assertEqual(ai.get_best_move(candidate_filter=feasible, candidate_preference=lambda _: False,
                                              fallback_preference=lambda m: m == '0002'), '0002')
            preferred = Mock(return_value=True)
            self.assertEqual(ai.get_best_move(candidate_filter=feasible, candidate_preference=preferred), '0001')
            preferred.assert_called_once_with('0001')
            with self.assertRaisesRegex(RuntimeError, 'No legal move'):
                ai.get_best_move(candidate_filter=lambda _: False)
            self.assertFalse(self.hw.pulses or self.hw.magnets)

    def test_interlock_interrupts_active_route(self):
        def stop_after_first_point():
            if self.hw.pulses:
                raise RuntimeError("sensor fault")
        with self.assertRaisesRegex(RuntimeError, "sensor fault"):
            self.arm.pick_and_place("a0", "a1", motion_guard=stop_after_first_point)
        self.assertEqual(len(self.hw.pulses), 4)
        self.assertFalse(self.hw.magnets)

    def test_stop_during_monitor_blocks_the_next_command(self):
        for command in ((None, 0, True), (None, 0, False), (self.arm.WAIT_XYZ, 0, None)):
            with self.subTest(command=command):
                hw = Recorder()
                arm = ChessArmController(hardware=hw, auto_home=False)
                with self.assertRaises(MotionError):
                    arm._run([command], motion_guard=arm.request_stop)
                self.assertFalse(hw.magnets or hw.pulses)

    def test_stop_drains_one_write_and_blocks_remaining_channels(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor

        entered, release = threading.Event(), threading.Event()
        arm = ChessArmController(hardware=self.hw, auto_home=False)

        def write(channel, pulse):
            entered.set()
            if not release.wait(5):
                raise TimeoutError("Driver was never released")
            self.hw.pulses.append((channel, pulse))

        self.hw.set_pwm_us = write
        with ThreadPoolExecutor(max_workers=2) as pool:
            move = pool.submit(arm.execute_move, *arm.WAIT_XYZ)
            try:
                self.assertTrue(entered.wait(2))
                stop = pool.submit(arm.request_stop)
                self.assertTrue(arm._stop.wait(2))
                self.assertFalse(stop.done())
            finally:
                release.set()
            stop.result(timeout=2)
            with self.assertRaises(MotionError):
                move.result(timeout=2)
        self.assertEqual([channel for channel, _ in self.hw.pulses], [0])

    def test_shutdown_still_turns_off_the_magnet_after_stop(self):
        from hardware import PCA9685Driver
        driver = PCA9685Driver.__new__(PCA9685Driver)
        driver.ch347 = Mock()
        driver.dev_idx, driver.gpio2_mask = 0, 4
        arm = ChessArmController(hardware=driver, auto_home=False)
        arm.request_stop()
        arm.shutdown()
        arm.shutdown()
        driver.ch347.CH347GPIO_Set.assert_called_once_with(0, 4, 4, 0)
        driver.ch347.CH347CloseDevice.assert_called_once_with(0)

    def test_avoid_stranding_arm_after_cannon_check(self):
        from main import ChessRobotOrchestrator
        import threading
        for first, unsafe, check in [('1715', '2324', '1545'), ('7775', '6364', '7545')]:
            board = ChessBoard()
            board.make_move(first)
            original = board.snapshot()
            controller = Mock(board=board, stop_event=threading.Event())
            accepts = ChessRobotOrchestrator._hardware_filter(controller, self.arm)
            self.assertFalse(accepts(unsafe))
            self.assertTrue(accepts('4344'))
            self.assertEqual(board.snapshot(), original)
            self.assertEqual(board.move_history, [first])
            self.assertFalse(self.hw.pulses or self.hw.magnets)
            board.make_move(unsafe)
            board.make_move(check)
            self.assertTrue(board.is_in_check(False))
            self.assertEqual(len(board.get_all_legal_moves(False)), 6)

    def test_opening_preference_also_considers_quiet_threats(self):
        from main import ChessRobotOrchestrator
        import threading
        for first, unsafe, alternative in [
                ('1715', '4344', '1214'), ('7775', '4344', '1214'),
                ('7770', '2324', '1214'), ('0908', '2324', '1215'),
                ('8988', '6364', '1215')]:
            with self.subTest(first=first):
                board = ChessBoard()
                board.make_move(first)
                state = board.snapshot()
                controller = Mock(board=board, stop_event=threading.Event())
                accepts = ChessRobotOrchestrator._hardware_filter(controller, self.arm)
                self.assertTrue(accepts(unsafe))
                # Preserve the original regression with linear interpolation.
                with patch.object(self.arm, '_transfer', self.arm._segment):
                    linear = ChessRobotOrchestrator._hardware_filter(controller, self.arm)
                    self.assertFalse(linear(unsafe, checks=2))
                self.assertEqual(accepts(unsafe, checks=2), first in ('1715', '7775', '7770'))
                self.assertTrue(accepts(alternative, checks=2))
                self.assertEqual(board.snapshot(), state)
                self.assertEqual(board.move_history, [first])
                self.assertFalse(self.hw.pulses or self.hw.magnets)

    def test_repeated_checks_need_a_reachable_continuation(self):
        from main import ChessRobotOrchestrator
        import threading
        for first, second, check in [('1715', '7747', '1545'), ('7775', '1747', '7545')]:
            board = ChessBoard()
            for move in (first, '4344', second):
                board.make_move(move)
            original = board.snapshot()
            controller = Mock(board=board, stop_event=threading.Event())
            accepts = ChessRobotOrchestrator._hardware_filter(controller, self.arm)
            self.assertTrue(accepts('6364'))
            self.assertFalse(accepts('6364', checks=2))
            self.assertTrue(accepts('1214', checks=2))
            self.assertEqual(board.snapshot(), original)
            self.assertEqual(board.move_history, [first, '4344', second])
            board.make_move('1214')
            board.make_move(check)
            next_turn = ChessRobotOrchestrator._hardware_filter(controller, self.arm)
            self.assertTrue(any(next_turn(m) for m in board.get_all_legal_moves(False)))
            controller.stop_event.set()
            self.assertFalse(next_turn('4445'))
            self.assertFalse(self.hw.pulses or self.hw.magnets)

    def test_second_black_move_anticipates_quiet_setup(self):
        from main import ChessRobotOrchestrator
        import threading
        for line, unsafe, alternative, threat in [
                ('1715 1214 1585', '4344', '6364', '8580'),
                ('1715 1214 7774', '4344', '1454', '1565'),
                ('0908 1215 2625', '0001', '1514', '0838')]:
            with self.subTest(line=line):
                board = ChessBoard()
                for move in line.split():
                    self.assertTrue(board.is_move_valid(move))
                    board.make_move(move)
                controller = Mock(board=board, stop_event=threading.Event())
                accepts = ChessRobotOrchestrator._hardware_filter(controller, self.arm)
                self.assertTrue(accepts(unsafe, checks=2))
                with patch.object(self.arm, '_transfer', self.arm._segment):
                    linear = ChessRobotOrchestrator._hardware_filter(controller, self.arm)
                    self.assertFalse(linear(unsafe, checks=2, quiet=True))
                self.assertEqual(accepts(unsafe, checks=2, quiet=True), line == '1715 1214 7774')
                self.assertTrue(accepts(alternative, checks=2, quiet=True))
                for move in (alternative, threat):
                    self.assertTrue(board.is_move_valid(move))
                    board.make_move(move)
                follow_up = ChessRobotOrchestrator._hardware_filter(controller, self.arm)
                self.assertTrue(any(follow_up(m) for m in board.get_all_legal_moves(False)))
                self.assertFalse(self.hw.pulses or self.hw.magnets)

    def test_quiet_threat_after_the_opening(self):
        from main import ChessRobotOrchestrator
        import threading
        for line, unsafe, alternative in [
            ('0908 1215 2625 1514 0838', '1434', '1444'),
            ('0908 1215 2625 7274 0838', '7434', '7444'),
        ]:
            board = ChessBoard()
            for move in line.split():
                self.assertTrue(board.is_move_valid(move))
                board.make_move(move)
            controller = Mock(board=board, stop_event=threading.Event())
            accepts = ChessRobotOrchestrator._hardware_filter(controller, self.arm)
            self.assertTrue(accepts(unsafe, checks=2))
            self.assertFalse(accepts(unsafe, checks=2, quiet=True))
            self.assertTrue(accepts(alternative, checks=2, quiet=True))
            board.make_move(alternative)
            self.assertFalse(board.is_move_valid('3834'))
        self.assertFalse(self.hw.pulses or self.hw.magnets)

    def test_forced_palace_move_is_not_a_rules_loss(self):
        from main import ChessRobotOrchestrator
        import threading
        board = ChessBoard()
        grid = [list('R...k....')] + [list('.........') for _ in range(8)] + [list('...K.....')]
        board.load_vision_grid(grid, red_turn=False)
        self.assertEqual(board.get_all_legal_moves(False), ['4041'])
        self.assertEqual(board.check_game_over(), '')
        controller = Mock(board=board, stop_event=threading.Event())
        self.assertFalse(ChessRobotOrchestrator._hardware_filter(controller, self.arm)('4041'))
        self.assertFalse(self.hw.pulses or self.hw.magnets)

    def test_measured_preflight_checks_both_pieces_without_writes(self):
        self.assertTrue(self.arm.measured_route_fits('i0', 'i1', {'i0': (0., 0.)}, False))
        self.assertFalse(self.arm.measured_route_fits('i0', 'i1', {'i0': (1., 0.)}, False))
        self.assertFalse(self.arm.measured_route_fits('i1', 'i0',
                                                      {'i1': (0., 0.), 'i0': (1., 0.)}, True))
        with self.assertRaises(MotionError):
            self.arm.measured_route_fits('e0', 'e1', {'e0': (0., 0.)}, False)
        self.arm.request_stop()
        with self.assertRaisesRegex(MotionError, 'stopped'):
            self.arm.measured_route_fits('i0', 'i1', {'i0': (1., 0.)}, False)
        self.assertFalse(self.hw.pulses or self.hw.magnets)

    def test_one_fresh_alternative_before_hardware_is_opened(self):
        import threading
        from main import ChessRobotOrchestrator
        from localization.vision_contract import board_to_grid
        from localization.vision_session import VisionSession

        board = ChessBoard()
        board.make_move('7770')
        grid = board_to_grid(board.snapshot())
        clock = [10.]
        session = VisionSession(clock=lambda: clock[0])
        frames = []

        def publish(square, dx):
            clock[0] += .05
            seq = len(frames) + 1
            frames.append(square)
            info = dict(valid=True, control_valid=True, robot_offset_mm=(dx, 0.),
                        frame_id=seq, captured_at=clock[0])
            session.publish(dict(grid_chars=grid, conf_grid=[[.99]*9 for _ in range(10)],
                                 frame_id=seq, captured_at=clock[0]), {square: info}, session.generation)

        publish('i0', 0.)
        session.synchronize_game(board)
        app = ChessRobotOrchestrator.__new__(ChessRobotOrchestrator)
        app.arm, app.board, app.ai = None, board, Mock(model_loaded=True)
        app.stop_event, app.pickup_timeout = threading.Event(), 2.
        app.vision, app.vs = Mock(), Mock()
        app.vision.prepare_action.side_effect = session.request_pick
        app.ai.get_best_move.side_effect = lambda candidate_filter, **kw: next(
            m for m in ('8081', '8082', '2324') if candidate_filter(m))

        def next_frame(timeout):
            self.assertEqual(session.mode, 'OBSERVING')
            self.assertIsNone(session.action)
            pos, = session.offset_request
            publish(pos, 1. if pos == 'i0' else 0.)

        with patch.object(session.condition, 'wait', next_frame), patch('control.PCA9685Driver') as driver:
            move, plan = app._prepare_hardware_move()
            driver.assert_not_called()
        self.assertEqual((move, plan['source'], plan['source_frame']), ('2324', 'c3', 3))
        self.assertEqual(frames, ['i0', 'i0', 'c3'])
        self.assertEqual(plan['offsets'], {'c3': (0., 0.)})
        self.assertEqual(session.mode, 'MOVING')
        self.assertEqual(board.move_history, ['7770'])

    def test_displaced_victim_allows_same_rook_on_a_fresh_frame(self):
        import threading
        from main import ChessRobotOrchestrator
        from localization.vision_session import VisionSession

        for dx in (0., 0.2):
            with self.subTest(source_dx=dx):
                board = ChessBoard()
                grid = [list('.........') for _ in range(10)]
                grid[0][4], grid[9][3], grid[0][8], grid[1][8] = 'k', 'K', 'C', 'r'
                board.load_vision_grid(grid, red_turn=False)
                clock, frames = [10.], []
                session = VisionSession(clock=lambda: clock[0])

                def publish(timeout=None):
                    self.assertIsNone(session.action)
                    self.assertLess(len(frames), 3)
                    frames.append(set(session.offset_request))
                    seq = len(frames)
                    clock[0] += .05
                    offsets = {sq: dict(valid=True, control_valid=True,
                                        robot_offset_mm=(1. if sq == 'i0' else dx, 0.),
                                        frame_id=seq, captured_at=clock[0]) for sq in frames[-1]}
                    session.publish(dict(grid_chars=grid, conf_grid=[[.99]*9 for _ in range(10)],
                                         frame_id=seq, captured_at=clock[0]), offsets, session.generation)

                publish()
                session.synchronize_game(board)
                app = ChessRobotOrchestrator.__new__(ChessRobotOrchestrator)
                app.arm, app.board, app.ai = self.arm, board, Mock(model_loaded=True)
                app.stop_event, app.pickup_timeout = threading.Event(), 2.
                app.vision, app.vs = Mock(), Mock()
                app.vision.prepare_action.side_effect = session.request_pick
                app.ai.get_best_move.side_effect = lambda candidate_filter, **kw: next(
                    m for m in ('8180', '8182') if candidate_filter(m))
                with patch.object(session.condition, 'wait', publish):
                    move, plan = app._prepare_hardware_move()
                self.assertEqual((move, plan['source_frame']), ('8182', 3))
                self.assertEqual(frames, [set(), {'i0', 'i1'}, {'i1'}])
                self.assertEqual(plan['offsets'], {'i1': (dx, 0.)})
                self.assertFalse(self.hw.pulses or self.hw.magnets or board.move_history)

    def test_only_legal_reply_outside_limits_is_not_a_loss(self):
        from main import ChessRobotOrchestrator
        import threading
        board = ChessBoard()
        grid = [list('.........') for _ in range(10)]
        grid[0][4], grid[9][3], grid[3][4] = 'k', 'K', 'R'
        board.load_vision_grid(grid, red_turn=False)
        self.assertEqual(board.get_all_legal_moves(False), ['4050'])
        self.assertFalse(board.check_game_over())
        app = Mock(board=board, stop_event=threading.Event())
        self.assertFalse(ChessRobotOrchestrator._hardware_filter(app, self.arm)('4050'))
        self.assertFalse(self.hw.pulses or self.hw.magnets)

    def test_only_one_alternate_and_no_retry_on_driver_or_sensor_failure(self):
        import threading
        from main import ChessRobotOrchestrator

        for fault, expected_attempts in [('limit', 2), ('sensor', 1), ('write', 1)]:
            with self.subTest(fault=fault):
                app = ChessRobotOrchestrator.__new__(ChessRobotOrchestrator)
                app.board = ChessBoard()
                app.board.make_move('7770')
                app.arm, app.ai = Mock(), Mock(model_loaded=True)
                app.enable_hardware, app.observation_only = True, False
                app.stop_event, app.pickup_timeout = threading.Event(), 1.
                app.vision, app.vs = Mock(error=None), Mock()
                app.vision.clock.return_value = 10.
                app.ai.get_best_move.side_effect = ['8081', '0001']
                app.arm.measured_route_fits.return_value = fault != 'limit'
                app.arm.pick_and_place.side_effect = MotionError('driver')
                if fault == 'sensor':
                    app.vision.check_motion.side_effect = RuntimeError('lost frame')

                def prepare(source, target, board, timeout, preflight):
                    offsets = {source: (1., 0.)}
                    if preflight(offsets):
                        return {'offsets': offsets, 'expires_at': 11.}

                app.vision.prepare_action.side_effect = prepare
                self.assertFalse(app._robot_move())
                self.assertTrue(app.stop_event.is_set())
                self.assertEqual(app.ai.get_best_move.call_count, expected_attempts)
                self.assertEqual(app.arm.pick_and_place.call_count, int(fault == 'write'))
                self.assertEqual(app.board.move_history, ['7770'])

    def test_black_turn_requires_vision_initialization(self):
        from main import main
        import io
        with patch('sys.argv', ['main.py', '--mode', 'hardware', '--turn', 'black']), \
                patch('sys.stderr', new_callable=io.StringIO) as stderr, self.assertRaises(SystemExit):
            main()
        self.assertIn('--turn black requires --initialize-from-vision', stderr.getvalue())

    def test_tick_limits_precede_all_writes(self):
        from hardware import PCA9685Driver, pwm_tick
        driver = PCA9685Driver.__new__(PCA9685Driver)
        driver.ch347 = Mock()
        driver.dev_idx, driver.i2c_addr = 0, 0x40
        for offset in (-1, -1.3, -2):
            with self.assertRaisesRegex(MotionError, 'Channel 8'):
                self.arm.pick_and_place('a0', 'a1', start_offset=(offset, 0))
            self.assertFalse(self.hw.pulses or self.hw.magnets)
        for us in (679, 680, 682.898, 2501, float('nan')):
            with self.assertRaises(ValueError):
                driver.set_pwm_us(8, us)
        driver.ch347.CH347StreamI2C.assert_not_called()
        for channel, limits in config.SERVO_CONFIG.items():
            for us in (limits['ref_us'], limits['max']):
                tick = pwm_tick(channel, us)
                self.assertTrue(limits['min'] <= tick * 20000 / 4096 <= limits['max'])
        driver.set_pwm_us(8, 684)
        data = driver.ch347.CH347StreamI2C.call_args.args[2]._obj
        self.assertEqual(data[4] | data[5] << 8, 140)

    def test_startup_failure_closes_only_an_open_device(self):
        import hardware
        for method in ('CH347OpenDevice', 'CH347I2C_Set', 'CH347StreamI2C', 'CH347GPIO_Set'):
            dll = Mock()
            getattr(dll, method).return_value = -1 if method == 'CH347OpenDevice' else False
            with patch.object(hardware, 'windll', create=True) as loader, patch('hardware.time.sleep'):
                loader.LoadLibrary.return_value = dll
                with self.assertRaises((RuntimeError, IOError)):
                    hardware.PCA9685Driver()
            if method == 'CH347OpenDevice':
                dll.CH347CloseDevice.assert_not_called()
            else:
                dll.CH347CloseDevice.assert_called_once_with(0)
            if method == 'CH347I2C_Set':
                dll.CH347StreamI2C.assert_not_called()

    def test_mate_and_stalemate(self):
        board = ChessBoard()
        self.assertEqual(board.check_game_over(), '')
        board.board = [[None] * 9 for _ in range(10)]
        board.board[0][4], board.board[9][4] = ('black', 'jiang'), ('red', 'shuai')
        board.board[4][4] = ('black', 'zu')
        board.board[7][0] = board.board[8][1] = ('black', 'ju')
        board.red_turn = False
        board.make_move('0709')
        self.assertIn('黑方胜利！（将死）', board.check_game_over())
        board.board[9][0] = None
        board.board[7][3] = board.board[7][5] = ('black', 'ju')
        self.assertIn('黑方胜利！（困毙）', board.check_game_over())
        self.assertTrue(board.red_turn)
