import csv
from io import StringIO
import unittest

from my_digitizer.calibration import build_calibration
from my_digitizer.datasets import DatasetManager
from my_digitizer.export import coordinates_csv, encode_csv_for_download


def simple_calibration():
    return build_calibration((0, 0), (10, 0), (0, 10), (0, 0), 10, 10)


class CsvExportTests(unittest.TestCase):
    def parse(self, text):
        return list(csv.reader(StringIO(text)))

    def test_exact_required_horizontal_csv_structure(self):
        manager = DatasetManager()
        first = manager.create("Dataset 1")
        second = manager.create("Dataset 2")
        third = manager.create("Dataset 3")
        first.points = [(0, 2), (1, 4), (2, 6)]
        second.points = [(3, 1), (2, 2), (5, 2)]
        third.points = [(5, 2), (4, 4), (3, 1)]

        self.assertEqual(
            self.parse(coordinates_csv(manager.datasets, simple_calibration())),
            [
                ["Dataset 1", "", "Dataset 2", "", "Dataset 3", ""],
                ["X", "Y", "X", "Y", "X", "Y"],
                ["0.0", "2.0", "3.0", "1.0", "5.0", "2.0"],
                ["1.0", "4.0", "2.0", "2.0", "4.0", "4.0"],
                ["2.0", "6.0", "5.0", "2.0", "3.0", "1.0"],
            ],
        )

    def test_unequal_lengths_pad_missing_coordinate_pairs(self):
        manager = DatasetManager()
        first = manager.create("Long")
        second = manager.create("Short")
        first.points = [(0, 0), (1, 1)]
        second.points = [(2, 2)]

        rows = self.parse(coordinates_csv(manager.datasets, simple_calibration()))
        self.assertEqual(rows[3], ["1.0", "1.0", "", ""])

    def test_empty_dataset_is_padded_beside_populated_dataset(self):
        manager = DatasetManager()
        populated = manager.create("Populated")
        manager.create("Empty")
        populated.points = [(3, 4)]

        rows = self.parse(coordinates_csv(manager.datasets, simple_calibration()))

        self.assertEqual(rows[0], ["Populated", "", "Empty", ""])
        self.assertEqual(rows[2], ["3.0", "4.0", "", ""])

    def test_empty_datasets_keep_both_header_rows(self):
        manager = DatasetManager()
        manager.create("Empty one")
        manager.create("Empty two")

        self.assertEqual(
            self.parse(coordinates_csv(manager.datasets, simple_calibration())),
            [
                ["Empty one", "", "Empty two", ""],
                ["X", "Y", "X", "Y"],
            ],
        )

    def test_export_contains_calibrated_coordinates_not_pixel_positions(self):
        manager = DatasetManager()
        dataset = manager.create()
        dataset.points = [(6, 7)]
        calibration = build_calibration(
            (2, 2), (10, 2), (2, 12), (0, 0), 5, 10
        )

        rows = self.parse(coordinates_csv(manager.datasets, calibration))

        self.assertEqual(rows[2], ["2.5", "5.0"])

    def test_custom_labels_and_csv_special_characters_are_escaped(self):
        manager = DatasetManager()
        dataset = manager.create('Curve, "A" — μ')
        dataset.points = [(1, 2)]

        output = coordinates_csv(
            manager.datasets, simple_calibration(), "Time, s", 'Value "µ"'
        )
        self.assertIn('"Curve, ""A"" — μ",', output)
        self.assertEqual(
            self.parse(output),
            [
                ['Curve, "A" — μ', ""],
                ["Time, s", 'Value "µ"'],
                ["1.0", "2.0"],
            ],
        )
        self.assertEqual(output.encode("utf-8").decode("utf-8"), output)

    def test_dataset_headers_align_with_unicode_axis_label_pairs(self):
        manager = DatasetManager()
        first = manager.create("Experiment 1")
        second = manager.create("Experiment 2")
        first.points = [(1, 2)]
        second.points = [(3, 4)]

        output = coordinates_csv(
            manager.datasets,
            simple_calibration(),
            "Time (s)",
            "Temperature (°C)",
        )

        self.assertEqual(
            self.parse(output)[:2],
            [
                ["Experiment 1", "", "Experiment 2", ""],
                [
                    "Time (s)",
                    "Temperature (°C)",
                    "Time (s)",
                    "Temperature (°C)",
                ],
            ],
        )
        self.assertEqual(
            output.encode("utf-8").decode("utf-8"), output
        )

    def test_download_encoding_includes_bom_and_preserves_unicode(self):
        csv_text = "Temperature (°C)\n"

        encoded = encode_csv_for_download(csv_text)

        self.assertTrue(encoded.startswith(b"\xef\xbb\xbf"))
        self.assertEqual(encoded.decode("utf-8-sig"), csv_text)

    def test_preserves_full_float_precision(self):
        manager = DatasetManager()
        dataset = manager.create()
        dataset.points = [(1, 3)]
        calibration = build_calibration(
            (0, 0), (3, 0), (0, 3), (0.12345678901234566, 0), 1, 1
        )

        rows = self.parse(coordinates_csv(manager.datasets, calibration))
        expected = repr(calibration.pixel_to_data((1, 3))[0])
        self.assertEqual(rows[2][0], expected)
        self.assertGreater(len(rows[2][0].partition(".")[2]), 10)

    def test_export_reflects_renames_deletions_and_point_edits(self):
        manager = DatasetManager()
        kept = manager.create("Before")
        removed = manager.create("Removed")
        kept.points = [(1, 1)]
        removed.points = [(2, 2)]

        manager.rename(kept.id, "After, edited")
        kept.points.append((3, 3))
        manager.delete(removed.id)
        rows = self.parse(coordinates_csv(manager.datasets, simple_calibration()))

        self.assertEqual(rows[0], ["After, edited", ""])
        self.assertEqual(rows[2:], [["1.0", "1.0"], ["3.0", "3.0"]])


if __name__ == "__main__":
    unittest.main()
