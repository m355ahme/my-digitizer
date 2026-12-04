"""Pixel-to-graph coordinate calibration for PlotTrace."""

from dataclasses import dataclass
import math

import numpy as np


AxisScale = str


class CalibrationError(ValueError):
    """Raised when calibration references cannot define a reliable transform."""


@dataclass(frozen=True)
class AffineCalibration:
    """Affine transform from image pixels to numerical graph coordinates."""

    pixel_origin: tuple[float, float]
    transformed_origin: tuple[float, float]
    matrix: tuple[tuple[float, float], tuple[float, float]]
    x_scale: AxisScale
    y_scale: AxisScale

    def pixel_to_data(self, pixel: tuple[float, float]) -> tuple[float, float]:
        """Convert an original-image pixel to graph values."""
        point = np.asarray(pixel, dtype=float)
        if point.shape != (2,) or not np.isfinite(point).all():
            raise CalibrationError("The selected pixel coordinates must be finite.")

        transformed = np.asarray(self.transformed_origin) + np.asarray(
            self.matrix
        ) @ (point - np.asarray(self.pixel_origin))
        values = (
            _from_transformed(float(transformed[0]), self.x_scale),
            _from_transformed(float(transformed[1]), self.y_scale),
        )
        return values

    def data_to_pixel(self, values: tuple[float, float]) -> tuple[float, float]:
        """Convert graph values back to original-image pixel coordinates."""
        try:
            data_point = np.asarray(values, dtype=float)
        except (OverflowError, TypeError, ValueError) as error:
            raise CalibrationError(
                "The graph coordinates must be finite numbers."
            ) from error
        if data_point.shape != (2,) or not np.isfinite(data_point).all():
            raise CalibrationError("The graph coordinates must be finite numbers.")

        transformed = np.asarray(
            [
                _to_transformed(float(data_point[0]), self.x_scale, "X"),
                _to_transformed(float(data_point[1]), self.y_scale, "Y"),
            ]
        )
        try:
            pixel = np.asarray(self.pixel_origin) + np.linalg.solve(
                np.asarray(self.matrix),
                transformed - np.asarray(self.transformed_origin),
            )
        except np.linalg.LinAlgError as error:
            raise CalibrationError("The calibration cannot be inverted.") from error
        if not np.isfinite(pixel).all():
            raise CalibrationError(
                "The converted image coordinates are outside the valid range."
            )
        return float(pixel[0]), float(pixel[1])


def _to_transformed(value: float, scale: AxisScale, axis: str) -> float:
    if not math.isfinite(value):
        raise CalibrationError(f"The {axis}-axis reference values must be finite.")
    if scale == "log":
        if value <= 0:
            raise CalibrationError(
                f"The {axis}-axis values must be positive for logarithmic scaling."
            )
        return math.log10(value)
    if scale == "linear":
        return value
    raise CalibrationError(f"Unknown {axis}-axis scale: {scale!r}.")


def _from_transformed(value: float, scale: AxisScale) -> float:
    if not math.isfinite(value):
        raise CalibrationError("The converted graph coordinates are outside the valid range.")
    if scale == "linear":
        return value
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        result = float(np.power(10.0, value))
    if not math.isfinite(result) or result <= 0:
        raise CalibrationError(
            "The converted logarithmic coordinate is outside the representable range."
        )
    return result


def build_calibration(
    origin_pixel: tuple[float, float],
    x_reference_pixel: tuple[float, float],
    y_reference_pixel: tuple[float, float],
    origin_values: tuple[float, float],
    x_reference_value: float,
    y_reference_value: float,
    x_scale: AxisScale = "linear",
    y_scale: AxisScale = "linear",
) -> AffineCalibration:
    """Build an affine transform from origin, X-axis and Y-axis references.

    Pixel Y increases downward. The two measured pixel-axis vectors are used as
    independent affine basis vectors, so rotated or skewed graph images work.
    """
    pixels = np.asarray(
        [origin_pixel, x_reference_pixel, y_reference_pixel], dtype=float
    )
    if pixels.shape != (3, 2) or not np.isfinite(pixels).all():
        raise CalibrationError("Select three finite calibration points on the image.")

    origin = pixels[0]
    x_vector = pixels[1] - origin
    y_vector = pixels[2] - origin
    x_length = float(np.linalg.norm(x_vector))
    y_length = float(np.linalg.norm(y_vector))
    if x_length < 1.0 or y_length < 1.0:
        raise CalibrationError(
            "Calibration points must be distinct; each axis reference must be at least "
            "one image pixel from the origin."
        )

    pixel_basis = np.column_stack((x_vector, y_vector))
    sine_of_angle = abs(float(np.linalg.det(pixel_basis))) / (x_length * y_length)
    if sine_of_angle < 1e-3 or float(np.linalg.cond(pixel_basis)) > 1e6:
        raise CalibrationError(
            "The calibration points are nearly collinear. Choose X and Y references "
            "farther apart and closer to perpendicular."
        )

    if len(origin_values) != 2:
        raise CalibrationError("Enter both numerical coordinates for the axis intersection.")
    transformed_origin = np.array(
        [
            _to_transformed(float(origin_values[0]), x_scale, "X"),
            _to_transformed(float(origin_values[1]), y_scale, "Y"),
        ]
    )
    transformed_x = _to_transformed(float(x_reference_value), x_scale, "X")
    transformed_y = _to_transformed(float(y_reference_value), y_scale, "Y")
    x_delta = transformed_x - transformed_origin[0]
    y_delta = transformed_y - transformed_origin[1]
    if math.isclose(x_delta, 0.0, rel_tol=1e-12, abs_tol=1e-12):
        raise CalibrationError(
            "The X-axis reference must have a different X value from the origin."
        )
    if math.isclose(y_delta, 0.0, rel_tol=1e-12, abs_tol=1e-12):
        raise CalibrationError(
            "The Y-axis reference must have a different Y value from the origin."
        )

    transformed_basis = np.diag([x_delta, y_delta])
    matrix = transformed_basis @ np.linalg.inv(pixel_basis)
    if not np.isfinite(matrix).all():
        raise CalibrationError("These references do not produce a valid axis range.")

    return AffineCalibration(
        pixel_origin=(float(origin[0]), float(origin[1])),
        transformed_origin=(
            float(transformed_origin[0]),
            float(transformed_origin[1]),
        ),
        matrix=(
            (float(matrix[0, 0]), float(matrix[0, 1])),
            (float(matrix[1, 0]), float(matrix[1, 1])),
        ),
        x_scale=x_scale,
        y_scale=y_scale,
    )
