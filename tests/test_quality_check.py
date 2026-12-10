import numpy as np
import pytest
from PIL import Image

from webapp.quality import check_quality


def textured_image(width=256, height=256):
    pixels = ((np.indices((height, width)).sum(axis=0) % 2) * 80 + 70).astype(np.uint8)
    return Image.fromarray(pixels).convert("RGB")


def test_adequate_size_exposure_and_sharpness_produce_no_warnings():
    assert check_quality(textured_image()) == []


@pytest.mark.parametrize("width,height", [(255, 256), (256, 255)])
def test_warns_when_either_dimension_is_small(width, height):
    assert check_quality(textured_image(width, height)) == [
        f"Image is small ({width}x{height}). Fine detail may be lost."
    ]


@pytest.mark.parametrize("level,warning", [
    (20, "Image is very dark (underexposed)."),
    (240, "Image is very bright (overexposed)."),
])
def test_flags_extreme_exposure(level, warning):
    assert warning in check_quality(Image.new("RGB", (256, 256), (level,) * 3))


def test_uniform_green_channel_is_flagged_as_blurry():
    assert check_quality(Image.new("RGB", (256, 256), (100,) * 3)) == [
        "Image looks blurry. Small lesions may not be visible."
    ]


def test_low_coverage_returns_coverage_warning():
    pixels = np.zeros((256, 256, 3), dtype=np.uint8)
    pixels[96:160, 96:160] = 100
    assert check_quality(Image.fromarray(pixels)) == [
        "Very little of the image looks like a retina. Is this a fundus photo?"
    ]
