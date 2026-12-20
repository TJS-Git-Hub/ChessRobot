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
        self.assertEqual(len(rejected), 31)
        self.assertIn('i0i1', rejected)  # Both endpoints pass, the path does not.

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
                self.assertFalse(accepts(unsafe, checks=2))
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
