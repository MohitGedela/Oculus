"""Preprocessing for the Oculus demo app.

Copied from the team's 02-preprocessing notebook (Kaggle, version 17), so the
app feeds the models exactly what they saw in training:

1. crop black borders (pixels > 10, rows/columns need > 1% retina pixels)
2. pad to square with black
3. resize to 512x512 (INTER_AREA)
4. Ben Graham: 4 x image - 4 x Gaussian blur (sigma = size / 30) + 128,
   then black out the background and the bright edge ring
   (retina mask eroded by 3% of the image size)
5. save as JPEG quality 95 (simulated here with an in-memory encode/decode)
"""

import cv2
import numpy as np
from PIL import Image

IMG_SIZE = 512
BLACK_THRESH = 10      # pixels darker than this count as black background
MIN_FRACTION = 0.01    # a row/column needs >1% retina pixels to count as retina
EDGE_FRAC = 0.03       # how much of the retina edge to remove after Ben Graham
JPEG_QUALITY = 95


def crop_black_borders(img):
    """Cut off the black area around the retina. Skips cropping if it looks unsafe."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = gray > BLACK_THRESH
    h, w = mask.shape
    rows = np.where(mask.sum(axis=1) > MIN_FRACTION * w)[0]
    cols = np.where(mask.sum(axis=0) > MIN_FRACTION * h)[0]
    if len(rows) == 0 or len(cols) == 0:
        return img
    cropped = img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    if cropped.shape[0] < 0.3 * h or cropped.shape[1] < 0.3 * w:
        return img
    return cropped


def pad_to_square(img):
    """Add black padding to the shorter side so the image is square (no stretching)."""
    h, w = img.shape[:2]
    side = max(h, w)
    top = (side - h) // 2
    left = (side - w) // 2
    return cv2.copyMakeBorder(img, top, side - h - top, left, side - w - left,
                              cv2.BORDER_CONSTANT, value=(0, 0, 0))


def resize(img, size=IMG_SIZE):
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def ben_graham(img, sigma=None, edge_frac=EDGE_FRAC):
    """Ben Graham lighting correction, with the bright edge ring removed. img is RGB."""
    if sigma is None:
        sigma = img.shape[0] / 30
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    out = cv2.addWeighted(img, 4, blur, -4, 128)
    retina = (cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) > BLACK_THRESH).astype(np.uint8)
    k = max(3, int(img.shape[0] * edge_frac))
    retina = cv2.erode(retina, np.ones((k, k), np.uint8))
    out[retina == 0] = 0
    return out


def jpeg_round_trip(img):
    """Encode and decode as JPEG quality 95, like cv2.imwrite in training."""
    ok, buffer = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                              [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return cv2.cvtColor(cv2.imdecode(buffer, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def looks_preprocessed(img):
    """True if the image already looks like a Ben Graham output (grey, centred on 128)."""
    retina = img[img.max(axis=2) > BLACK_THRESH].astype(int)
    if len(retina) == 0:
        return False
    colour_spread = (abs(retina[:, 0] - retina[:, 1]) + abs(retina[:, 1] - retina[:, 2])).mean()
    return colour_spread < 30 and 100 < retina.mean() < 160


def preprocess(pil_image, already_processed=None):
    """Return the 512x512 Ben Graham image (as a PIL image) the models expect.

    If already_processed is True, the image is assumed to come straight from
    the processed_bg folder, so it is only resized to 512 if needed.
    """
    img = np.array(pil_image.convert("RGB"))
    if already_processed is None:
        already_processed = looks_preprocessed(img)
    if already_processed:
        if img.shape[:2] != (IMG_SIZE, IMG_SIZE):
            img = resize(img)
        return Image.fromarray(img)
    img = crop_black_borders(img)
    img = pad_to_square(img)
    img = resize(img)
    img = ben_graham(img)            # applied to the in-memory image, as in training
    img = jpeg_round_trip(img)
    return Image.fromarray(img)
