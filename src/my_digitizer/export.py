"""Calibrated coordinate tables and CSV export for PlotTrace."""

import csv
from io import StringIO

from my_digitizer.calibration import AffineCalibration
from my_digitizer.datasets import Dataset


def calibrated_coordinates(
    datasets: list[Dataset],
    calibration: AffineCalibration,
) -> list[list[tuple[float, float]]]:
    """Convert each dataset's stored image pixels to graph coordinates."""
    return [
        [calibration.pixel_to_data(point) for point in dataset.points]
        for dataset in datasets
    ]


def coordinates_csv(
    datasets: list[Dataset],
    calibration: AffineCalibration,
    x_label: str = "X",
    y_label: str = "Y",
) -> str:
    """Serialize datasets side by side using the required two-row header."""
    coordinates = calibrated_coordinates(datasets, calibration)
    output = StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")

    dataset_header: list[str] = []
    axis_header: list[str] = []
    for dataset in datasets:
        dataset_header.extend((dataset.name, ""))
        axis_header.extend((x_label, y_label))
    writer.writerow(dataset_header)
    writer.writerow(axis_header)

    row_count = max((len(points) for points in coordinates), default=0)
    for row_index in range(row_count):
        row: list[str | float] = []
        for points in coordinates:
            if row_index < len(points):
                row.extend(points[row_index])
            else:
                row.extend(("", ""))
        writer.writerow(row)

    return output.getvalue()


def encode_csv_for_download(csv_text: str) -> bytes:
    """Encode CSV with a UTF-8 BOM for spreadsheet compatibility."""
    return csv_text.encode("utf-8-sig")
