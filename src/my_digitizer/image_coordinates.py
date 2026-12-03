"""Image click coordinate mapping utilities."""

import math


def map_click_to_image(
    click: dict[str, int | float], image_size: tuple[int, int]
) -> tuple[int, int]:
    """Scale a displayed-image click to integer pixels in the original image."""
    display_x = float(click["x"])
    display_y = float(click["y"])
    display_width = float(click["width"])
    display_height = float(click["height"])
    if not all(
        math.isfinite(value)
        for value in (display_x, display_y, display_width, display_height)
    ):
        raise ValueError("The image-clicking component returned invalid coordinates.")
    if display_width <= 0 or display_height <= 0:
        raise ValueError("The image-clicking component returned invalid dimensions.")

    image_width, image_height = image_size
    x = round(display_x * image_width / display_width)
    y = round(display_y * image_height / display_height)
    return (
        min(max(x, 0), image_width - 1),
        min(max(y, 0), image_height - 1),
    )
