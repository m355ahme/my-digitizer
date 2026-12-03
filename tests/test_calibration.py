import math
import unittest

from my_digitizer.calibration import CalibrationError, build_calibration


class CalibrationTests(unittest.TestCase):
    def test_linear_axes_with_nonzero_origin(self):
        calibration = build_calibration(
            (20, 30), (120, 30), (20, 130), (5, -2), 25, 18
        )
        self.assertAlmostEqual(calibration.pixel_to_data((70, 80))[0], 15)
        self.assertAlmostEqual(calibration.pixel_to_data((70, 80))[1], 8)

    def test_rotated_graph_axes_and_downward_pixel_y(self):
        calibration = build_calibration(
            (100, 100), (170, 170), (30, 170), (2, 4), 9, -6
        )
        self.assertAlmostEqual(calibration.pixel_to_data((170, 170))[0], 9)
        self.assertAlmostEqual(calibration.pixel_to_data((170, 170))[1], 4)
        self.assertAlmostEqual(calibration.pixel_to_data((30, 170))[0], 2)
        self.assertAlmostEqual(calibration.pixel_to_data((30, 170))[1], -6)
        self.assertAlmostEqual(calibration.pixel_to_data((100, 100))[0], 2)
        self.assertAlmostEqual(calibration.pixel_to_data((100, 100))[1], 4)

    def test_log_log_conversion(self):
        calibration = build_calibration(
            (0, 0), (100, 0), (0, 100), (10, 0.1), 1000, 100, "log", "log"
        )
        self.assertAlmostEqual(calibration.pixel_to_data((50, 50))[0], 100)
        self.assertAlmostEqual(calibration.pixel_to_data((50, 50))[1], math.sqrt(10))

    def test_linear_log_and_log_linear_conversions(self):
        linear_log = build_calibration(
            (0, 0), (100, 0), (0, 100), (-3, 0.01), 7, 100, "linear", "log"
        )
        self.assertAlmostEqual(linear_log.pixel_to_data((50, 50))[0], 2)
        self.assertAlmostEqual(linear_log.pixel_to_data((50, 50))[1], 1)

        log_linear = build_calibration(
            (0, 0), (100, 0), (0, 100), (0.01, -8), 100, 12, "log", "linear"
        )
        self.assertAlmostEqual(log_linear.pixel_to_data((50, 50))[0], 1)
        self.assertAlmostEqual(log_linear.pixel_to_data((50, 50))[1], 2)

    def test_rejects_coincident_and_nearly_collinear_points(self):
        with self.assertRaisesRegex(CalibrationError, "distinct"):
            build_calibration((10, 10), (10, 10), (20, 30), (0, 0), 1, 1)
        with self.assertRaisesRegex(CalibrationError, "nearly collinear"):
            build_calibration((0, 0), (100, 0), (200, 0.01), (0, 0), 1, 1)

    def test_rejects_invalid_log_values_and_axis_ranges(self):
        with self.assertRaisesRegex(CalibrationError, "must be positive"):
            build_calibration((0, 0), (100, 0), (0, 100), (0, 1), 10, 10, "log")
        with self.assertRaisesRegex(CalibrationError, "must be positive"):
            build_calibration(
                (0, 0), (100, 0), (0, 100), (1, 1), 0, 10, "log"
            )
        with self.assertRaisesRegex(CalibrationError, "different X value"):
            build_calibration((0, 0), (100, 0), (0, 100), (3, 0), 3, 10)
        with self.assertRaisesRegex(CalibrationError, "different Y value"):
            build_calibration((0, 0), (100, 0), (0, 100), (0, 7), 10, 7)


if __name__ == "__main__":
    unittest.main()
