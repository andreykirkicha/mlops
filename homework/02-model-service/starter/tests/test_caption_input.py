"""Дополнительные проверки допустимой границы и неподдерживаемого формата."""

from io import BytesIO

import pytest
from PIL import Image
from pydantic import ValidationError

from model import CaptionInput


def test_png_at_pixel_limit_is_accepted() -> None:
    """Ловит ошибочное отклонение PNG ровно на границе 1 048 576 пикселей."""
    out = BytesIO()
    Image.new("RGB", (1024, 1024)).save(out, format="PNG")
    image = out.getvalue()

    value = CaptionInput(image=image)

    assert value.image == image


def test_valid_gif_is_rejected() -> None:
    """Ловит принятие корректного GIF, хотя разрешены только JPEG и PNG."""
    out = BytesIO()
    Image.new("RGB", (16, 16)).save(out, format="GIF")

    with pytest.raises(ValidationError, match="Only JPEG and PNG are supported"):
        CaptionInput(image=out.getvalue())
