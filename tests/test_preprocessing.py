import numpy as np
import pytest
from PIL import Image

from webapp.preprocessing import ben_graham, crop_black_borders, pad_to_square, preprocess, resize


def test_crop_removes_black_border():
    image = np.zeros((100, 120, 3), dtype=np.uint8)
    image[20:80, 20:100] = (180, 70, 35)
    np.testing.assert_array_equal(crop_black_borders(image), image[20:80, 20:100])


@pytest.mark.parametrize("has_small_patch", [False, True])
def test_crop_preserves_blank_or_unsafe_crop(has_small_patch):
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    if has_small_patch:
        image[10:20, 10:20] = 100
    np.testing.assert_array_equal(crop_black_borders(image), image)


@pytest.mark.parametrize("shape", [(3, 6), (6, 3)])
def test_pad_centers_image_without_stretching(shape):
    height, width = shape
    image = np.full((height, width, 3), 120, dtype=np.uint8)
    expected = np.zeros((6, 6, 3), dtype=np.uint8)
    top, left = (6 - height) // 2, (6 - width) // 2
    expected[top:top + height, left:left + width] = image
    np.testing.assert_array_equal(pad_to_square(image), expected)


def test_resize_returns_requested_square():
    image = np.full((16, 32, 3), 120, dtype=np.uint8)
    np.testing.assert_array_equal(resize(image, size=8), np.full((8, 8, 3), 120, dtype=np.uint8))


def test_ben_graham_centers_flat_interior_and_masks_border():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[20:80, 20:80] = (180, 70, 35)
    processed = ben_graham(image, sigma=2)
    assert processed.shape == image.shape
    assert processed.dtype == np.uint8
    assert processed[50, 50].tolist() == [128, 128, 128]
    assert processed[0, 0].tolist() == [0, 0, 0]
    assert processed[20, 50].tolist() == [0, 0, 0]


@pytest.mark.parametrize("already_processed", [False, True])
def test_preprocess_returns_512_square_rgb(already_processed):
    image = Image.new("L", (300, 220), 100)
    processed = preprocess(image, already_processed=already_processed)
    assert processed.size == (512, 512)
    assert processed.mode == "RGB"
    expected = 100 if already_processed else 128
    assert processed.getpixel((256, 256)) == (expected,) * 3
