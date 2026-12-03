import unittest

from my_digitizer.image_coordinates import map_click_to_image


class ImageCoordinateTests(unittest.TestCase):
    def test_scales_display_click_to_original_image_pixels(self):
        click = {"x": 400, "y": 300, "width": 800, "height": 600}
        self.assertEqual(map_click_to_image(click, (1600, 1200)), (800, 600))

    def test_clamps_edge_clicks_to_original_image_bounds(self):
        click = {"x": 800, "y": 600, "width": 800, "height": 600}
        self.assertEqual(map_click_to_image(click, (1600, 1200)), (1599, 1199))

    def test_rejects_non_finite_click_coordinates(self):
        click = {"x": float("nan"), "y": 1, "width": 800, "height": 600}
        with self.assertRaisesRegex(ValueError, "invalid coordinates"):
            map_click_to_image(click, (1600, 1200))


if __name__ == "__main__":
    unittest.main()
