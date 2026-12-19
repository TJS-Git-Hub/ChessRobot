"""Inspect board geometry and raw pulse limits without opening CH347."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from control import ChessArmController, MotionError
from kinematics import KinematicsSolver


def check_board():
    for column in 'abcdefghi':
        for row in range(10):
            position = f'{column}{row}'
            xyz = ChessArmController.board_to_physical(position)
            yield position, xyz, KinematicsSolver.solve_ik(*xyz)


if __name__ == '__main__':
    arm = ChessArmController(hardware=object(), auto_home=False)
    failed = False
    for z in (config.BOARD_Z, config.BOARD_Z + 8, config.SAFE_Z):
        unreachable, limited = [], []
        for name, (x, y, _), _ in check_board():
            if arm.solver.solve_ik(x, y, z) is None:
                unreachable.append(name)
                continue
            try:
                arm.checked_pwm((x, y, z))
            except MotionError:
                limited.append(name)
        print(f'z={z} mm: IK rejected {len(unreachable)}/90 {unreachable}, PWM rejected {len(limited)}/90 {limited}')
        failed |= bool(unreachable or limited)
    sys.exit(int(failed))
