"""Image click coordinate mapping utilities."""

import math


def calculate_image_viewport(
    image_size: tuple[int, int],
    zoom: float = 1.0,
    horizontal_position: float = 0.5,
    vertical_position: float = 0.5,
) -> tuple[int, int, int, int]:
    """Return the source-image crop for a zoom level and normalized pan positions."""
    image_width, image_height = image_size
    values = (zoom, horizontal_position, vertical_position)
    if image_width <= 0 or image_height <= 0 or not all(
        math.isfinite(float(value)) for value in values
    ):
        raise ValueError("The image view contains invalid dimensions or positions.")
    if zoom < 1:
        raise ValueError("Zoom must be at least 100%.")

    viewport_width = max(1, round(image_width / zoom))
    viewport_height = max(1, round(image_height / zoom))
    horizontal_position = min(max(horizontal_position, 0.0), 1.0)
    vertical_position = min(max(vertical_position, 0.0), 1.0)
    left = round((image_width - viewport_width) * horizontal_position)
    top = round((image_height - viewport_height) * vertical_position)
    return (
        left,
        top,
        left + viewport_width,
        top + viewport_height,
    )


def map_click_to_image(
    click: dict[str, int | float],
    image_size: tuple[int, int],
    viewport: tuple[int, int, int, int] | None = None,
) -> tuple[int, int]:
    """Map a click on a displayed image or crop to original-image pixels."""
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
    if viewport is None:
        left, top, right, bottom = 0, 0, image_width, image_height
    else:
        left, top, right, bottom = viewport
        if not (0 <= left < right <= image_width and 0 <= top < bottom <= image_height):
            raise ValueError("The image viewport is outside the original image.")
    x = round(left + display_x * (right - left) / display_width)
    y = round(top + display_y * (bottom - top) / display_height)
    return (
        min(max(x, left), right - 1),
        min(max(y, top), bottom - 1),
    )
