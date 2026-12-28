"""Hardware-free failure injection for the two independent bench tools."""
import ctypes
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
