"""Hardware-free failure injection for the two independent bench tools."""
import ctypes
import runpy
import unittest
from unittest.mock import Mock, patch

from tools import calibrate_servo as servo, test_electromagnet as magnet


@patch("builtins.print")
class CleanupTests(unittest.TestCase):
    def test_calibration_always_closes(self, _):
        for error in (EOFError(), OSError(), KeyboardInterrupt()):
            driver = Mock()
            driver.close.side_effect = RuntimeError("close")
            with patch.object(servo, "PCA9685Driver", return_value=driver), \
                    patch.object(servo, "_calibrate", side_effect=error), \
                    self.assertRaises(type(error)) as result:
                servo.calibrate()
            self.assertIs(result.exception, error)
            driver.close.assert_called_once_with()

    def test_calibration_exit_status_and_partial_results(self, output):
        for keys, code in ((["", "q"], 2), (["", "s", "q"], 2),
                           (["", "s", "s", "s", "s"], 0), (EOFError(), 1),
                           (KeyboardInterrupt(), 130), (OSError("PWM"), 1)):
            driver = Mock()
            if isinstance(keys, OSError):
                driver.set_pwm_us.side_effect = keys
            output.reset_mock()
            with self.subTest(keys=keys), patch("hardware.PCA9685Driver", return_value=driver), \
                    patch("time.sleep"), patch("builtins.input", side_effect=keys), \
                    patch("traceback.print_exc"), self.assertRaises(SystemExit) as result:
                runpy.run_path(servo.__file__, run_name="__main__")
            self.assertEqual(result.exception.code, code)
            driver.close.assert_called_once_with()
            text = " ".join(str(c) for c in output.call_args_list)
            self.assertEqual("标定完成" in text, code == 0)
            self.assertEqual("SERVO_CONFIG =" in text, code == 0)
            if code == 2:
                self.assertIn("部分结果", text)
                self.assertIn(f"已确认 {len(keys) - 2}/4", text)

    def test_open_failure_never_closes_an_invalid_handle(self, _):
        for handle in (None, -1, ctypes.c_void_p(-1).value):
            driver = Mock()
            driver.CH347OpenDevice.return_value = handle
            with patch.object(magnet, "_load_driver", return_value=driver), self.assertRaises(RuntimeError):
                magnet.Electromagnet()
            driver.CH347CloseDevice.assert_not_called()

    def test_gpio_failure_on_init_or_close(self, _):
        for writes in ([False], [True, False]):
            driver = Mock()
            driver.CH347GPIO_Set.side_effect = writes
            driver.CH347CloseDevice.side_effect = OSError("close")
            with patch.object(magnet, "_load_driver", return_value=driver), \
                    self.assertRaisesRegex(RuntimeError, "GPIO_Set"):
                with magnet.Electromagnet(3):
                    pass
            driver.CH347CloseDevice.assert_called_once_with(3)

    def test_body_exception_survives_cleanup_and_close_is_idempotent(self, _):
        driver = Mock()
        driver.CH347GPIO_Set.side_effect = [True, False]
        with patch.object(magnet, "_load_driver", return_value=driver), self.assertRaises(EOFError):
            with magnet.Electromagnet() as device:
                raise EOFError()
        device.close()
        driver.CH347CloseDevice.assert_called_once_with(0)
