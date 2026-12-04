import unittest

from my_digitizer.image_coordinates import (
    calculate_image_viewport,
    map_click_to_image,
)


class ImageCoordinateTests(unittest.TestCase):
    def test_scales_display_click_to_original_image_pixels(self):
        click = {"x": 400, "y": 300, "width": 800, "height": 600}
        self.assertEqual(map_click_to_image(click, (1600, 1200)), (800, 600))

    def test_clamps_edge_clicks_to_original_image_bounds(self):
        click = {"x": 800, "y": 600, "width": 800, "height": 600}
        self.assertEqual(map_click_to_image(click, (1600, 1200)), (1599, 1199))

    def test_maps_zoomed_crop_click_to_original_image_pixels(self):
        viewport = (400, 200, 1200, 800)
        click = {"x": 200, "y": 150, "width": 400, "height": 300}
        self.assertEqual(
            map_click_to_image(click, (1600, 1200), viewport),
            (800, 500),
        )

    def test_clamps_crop_edge_click_to_visible_image_bounds(self):
        viewport = (400, 200, 1200, 800)
        click = {"x": 400, "y": 300, "width": 400, "height": 300}
        self.assertEqual(
            map_click_to_image(click, (1600, 1200), viewport),
            (1199, 799),
        )

    def test_calculates_zoom_viewport_with_horizontal_and_vertical_offsets(self):
        self.assertEqual(
            calculate_image_viewport((1600, 1200), 2, 1, 0),
            (800, 0, 1600, 600),
        )

    def test_zoomed_marker_coordinate_stays_anchored_in_original_image(self):
        viewport = calculate_image_viewport((100, 80), 2, 1, 1)
        # A marker stored at source pixel (75, 60) appears at (25, 20) in the crop.
        click = {"x": 25, "y": 20, "width": 50, "height": 40}
        self.assertEqual(
            map_click_to_image(click, (100, 80), viewport),
            (75, 60),
        )

    def test_rejects_non_finite_click_coordinates(self):
        click = {"x": float("nan"), "y": 1, "width": 800, "height": 600}
        with self.assertRaisesRegex(ValueError, "invalid coordinates"):
            map_click_to_image(click, (1600, 1200))


if __name__ == "__main__":
    unittest.main()
