import time
import threading
import math
import config
from hardware import PCA9685Driver, pwm_tick
from kinematics import KinematicsSolver


class MotionError(RuntimeError):
    """A command failed; physical board recovery requires inspection."""


class ChessArmController:

    def __init__(self, hardware=None, solver=None, auto_home=True):

        self.col_map = {char: i for i, char in enumerate("abcdefghi")}

        self.hw = hardware if hardware is not None else PCA9685Driver()
        self._stop = threading.Event()
        self._write_lock = threading.RLock()
        self._closed = False

        self.solver = solver if solver is not None else KinematicsSolver()



        # 预设位置

        self.WAIT_XYZ = (220, 50, 150)  # 右侧高处待命 (倒U)

        self.GRAVEYARD_XYZ = (220, 120, config.BOARD_Z+20)  # 棋盘外弃子区



        # 当前坐标初始化

        self.cur_x, self.cur_y, self.cur_z = self.WAIT_XYZ

        if auto_home:
            try:
                self.go_to_wait()
            except Exception:
                self.hw.close()
                raise



    @staticmethod
    def board_to_physical(pos_str, offset_x=0.0, offset_y=0.0):
        """
        输入: 'a0' (黑方视角右下角黑车)
        offset_x: 机械臂X轴物理偏置 (mm, 向右为正, 向左为负)
        offset_y: 机械臂Y轴物理偏置 (mm, 向远端为正, 向近端为负)
        输出: (x, y, z) 物理坐标 (mm)
        """
        col_char = pos_str[0].lower()
        row = int(pos_str[1:])

        if col_char not in "abcdefghi" or row not in range(10):
            raise ValueError("Board coordinate must be a0..i9")
        col_idx = ord(col_char) - ord('a')

        # 1. X 轴计算 (左右) + 物理毫米偏置补偿
        # 机械臂在 e0 正后方。黑方第一视角下：a列在最右侧(+), i列在最左侧(-)
        x = (4 - col_idx) * config.SQUARE_WIDTH + float(offset_x)

        # 2. Y 轴计算 (前后) + 物理毫米偏置补偿
        # 机械臂在黑方底线 (row 0) 后方，row 越大，距离 y 越远
        y = config.BOARD_ORIGIN_Y
        if row <= 4:
            # 黑方半场 (row: 0, 1, 2, 3, 4)
            y += row * config.SQUARE_HEIGHT
        else:
            # 红方半场 (row: 5, 6, 7, 8, 9)，跨越楚河汉界
            y += (4 * config.SQUARE_HEIGHT) + config.RIVER_HEIGHT + ((row - 5) * config.SQUARE_HEIGHT)
        y += float(offset_y)

        # 3. Z 轴
        z = config.BOARD_Z

        return round(x, 2), round(y, 2), z



    CHANNELS = (0, 4, 8, 12)

    def checked_pwm(self, point):
        """Return raw commands only when all four axes fit their calibration."""
        if not all(math.isfinite(v) for v in point):
            raise MotionError("Invalid Cartesian target")
        angles = self.solver.solve_ik(*point)
        if angles is None:
            raise MotionError(f"Unreachable target {point}; no pickup started")
        pulses = tuple(self.solver.angle_to_pwm(*angles))
        if len(pulses) != len(self.CHANNELS):
            raise MotionError("Incomplete servo command")
        for channel, us in zip(self.CHANNELS, pulses):
            try:
                pwm_tick(channel, us)
            except ValueError as exc:
                error = self._ElbowLimit if channel == 8 and math.isfinite(us) else MotionError
                raise error(f"{exc} at {point}; no pickup started") from exc
        return pulses

    def _check_stop(self):
        if self._stop.is_set():
            raise MotionError("Motion stopped; inspect the physical board before restarting")

    def _write(self, command, *args):
        # Recheck after the motion guard, immediately before each driver call.
        with self._write_lock:
            self._check_stop()
            command(*args)

    def _send(self, point, pulses):
        for channel, us in zip(self.CHANNELS, pulses):
            self._write(self.hw.set_pwm_us, channel, us)
        self.cur_x, self.cur_y, self.cur_z = point

    def execute_move(self, x, y, z):
        self._check_stop()
        point = (x, y, z)
        self._send(point, self.checked_pwm(point))
        return True

    class _ElbowLimit(MotionError):
        """Elbow command rejected during preflight."""

    def _segment(self, origin, target, duration):
        steps = max(1, int(duration * 50))
        delta = tuple(b-a if abs(b-a) > 0.1 else 0.0 for a, b in zip(origin, target))
        for i in range(1, steps + 1):
            point = target if i == steps else tuple(a+d*i/steps for a, d in zip(origin, delta))
            yield point, self.checked_pwm(point), duration / steps

    def _transfer(self, origin, target, duration):
        # Discard the entire failed chord. Route only between the clearance
        # plane and WAIT or across that plane, never during vertical contact.
        try:
            return list(self._segment(origin, target, duration))
        except self._ElbowLimit:
            if (min(origin[2], target[2]) != config.SAFE_Z or duration <= 0
                    or origin[:2] == target[:2]
                    or (origin[2] != target[2] and self.WAIT_XYZ not in (origin, target))):
                raise
            self.checked_pwm(target)
            via = (0.0, self.board_to_physical('e4')[1], config.SAFE_Z)
            if via in (origin, target):
                raise
            # Neither leg should require a faster nominal Cartesian transfer.
            speed = math.dist(origin, target) / duration
            commands = []
            for start, end in ((origin, via), (via, target)):
                seconds = max(duration, math.dist(start, end) / speed)
                commands.extend(self._segment(start, end, seconds))
            return commands

    def _compile(self, route):
        """Compile every segment before sending any PWM or magnet command."""
        self._check_stop()
        origin = self.cur_x, self.cur_y, self.cur_z
        self.checked_pwm(origin)
        commands = []
        for target, duration, magnet in route:
            if not math.isfinite(duration) or duration < 0:
                raise MotionError("Invalid duration")
            if target is None:
                commands.append((None, magnet, duration))
                continue
            commands.extend(self._transfer(origin, target, duration))
            origin = target
        return commands

    def _run(self, route, before_motion=None, motion_guard=None):
        commands = self._compile(route)
        if before_motion is not None:
            before_motion()
        for point, value, delay in commands:
            self._check_stop()
            if motion_guard is not None:
                motion_guard()
            if point is not None:
                self._send(point, value)
            elif value is not None:
                self._write(self.hw.set_magnet, value)
            if self._stop.wait(delay):
                raise MotionError("Motion interrupted")
        return True

    def _return_route(self, x, y):
        yield (x, y, config.SAFE_Z), 0.8, None
        yield self.WAIT_XYZ, 1.5, None

    def go_to_wait(self):
        return self._run(self._return_route(self.cur_x, self.cur_y))

    def move_to_smooth(self, tx, ty, tz, duration=1.2):
        return self._run([((tx, ty, tz), duration, None)])

    def request_stop(self):
        # Block the next channel immediately, then drain any in-flight write.
        # Never hold this lock across vision checks or trajectory delays.
        self._stop.set()
        with self._write_lock:
            pass

    @staticmethod
    def _contact(xyz, pickup):
        """Keep the original hover, vertical approach and release timing."""
        x, y, z = xyz
        high = (x, y, config.SAFE_Z)
        hover = (x, y, config.BOARD_Z + 8.0)
        yield high, 1.2, None
        yield hover, 0.6, None
        yield None, 0.3, None
        yield (x, y, z), 0.5, None
        if not pickup:
            yield None, 0.1, None
        yield None, 0.5 if pickup else 0.6, pickup
        yield hover, 0.6, None
        yield None, 0.2, None
        yield high, 0.8, None

    def _route(self, start, end, start_offset, end_offset, return_to_wait, target_offset=None):
        if target_offset is not None:
            yield from self._contact(self.board_to_physical(end, *target_offset), True)
            gx, gy, _ = self.GRAVEYARD_XYZ
            yield (gx, gy, config.SAFE_Z), 1.2, None
            yield self.GRAVEYARD_XYZ, 0.8, None
            yield None, 0.5, False
            yield (gx, gy, config.SAFE_Z), 0.8, None
        destination = self.board_to_physical(end, *end_offset)
        yield from self._contact(self.board_to_physical(start, *start_offset), True)
        yield from self._contact(destination, False)
        if return_to_wait:
            yield from self._return_route(*destination[:2])

    def measured_route_fits(self, start, end, offsets, capture):
        """Dry run only. Retry solely for a finite elbow limit with a displaced piece."""
        pickup = offsets[start]
        victim = offsets[end] if capture else None
        try:
            self._compile(self._route(start, end, pickup, (0., 0.), True, victim))
        except self._ElbowLimit:
            self._check_stop()
            if not (any(pickup) or (capture and any(victim))):
                raise
            return False
        return True

    def can_plan(self, start, end, capture=False):
        zero = (0.0, 0.0)
        try:
            self._compile(self._route(start, end, zero, zero, True, zero if capture else None))
        except MotionError:
            return False
        return True

    def pick_and_place(self, start, end, start_offset=(0.0, 0.0), end_offset=(0.0, 0.0),
                       return_to_wait=True, before_motion=None, motion_guard=None):
        return self._run(self._route(start, end, start_offset, end_offset, return_to_wait), before_motion, motion_guard)

    def capture(self, start, end, target_offset=(0.0, 0.0), start_offset=(0.0, 0.0),
                return_to_wait=True, before_motion=None, motion_guard=None):
        route = self._route(start, end, start_offset, (0.0, 0.0), return_to_wait, target_offset)
        return self._run(route, before_motion, motion_guard)

    def shutdown(self):
        if self._closed:
            return
        self.request_stop()
        self._closed = True
        # Do not start a home motion after a failed/partial action.
        self.hw.close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--confirm-wait-pose', action='store_true', required=True)
    parser.parse_args()
    arm = ChessArmController()
    try:
        arm.pick_and_place("a0", "a6")
        #arm.pick_and_place("a0", "a2")
        #arm.pick_and_place("h0","g2")
        # 示例：吃掉 c6 的子并移动 e5 到 c6
        #arm.capture("e5", "c6")
    finally:
        arm.shutdown()
