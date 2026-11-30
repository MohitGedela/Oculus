"""Simple image checks for the demo app.

These only produce warnings. The image is still analysed, but the warnings are
shown so the user knows the result may be less reliable.
"""

import cv2
import numpy as np

MIN_SIZE = 256            # smaller images lose lesion detail
DARK_MEAN = 25            # mean brightness of the retina below this = too dark
BRIGHT_MEAN = 230         # above this = overexposed
BLUR_THRESHOLD = 15       # variance of the Laplacian on the green channel
MIN_RETINA_FRACTION = 0.2 # retina should cover at least 20% of the image


def check_quality(pil_image):
    """Return a list of warning strings (empty if nothing looks wrong)."""
    img = np.array(pil_image.convert("RGB"))
    h, w = img.shape[:2]
    warnings = []

    if min(h, w) < MIN_SIZE:
        warnings.append(f"Image is small ({w}x{h}). Fine detail may be lost.")

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    retina = gray > 7
    fraction = retina.mean()
    if fraction < MIN_RETINA_FRACTION:
        warnings.append("Very little of the image looks like a retina. Is this a fundus photo?")
        return warnings

    mean = gray[retina].mean()
    if mean < DARK_MEAN:
        warnings.append("Image is very dark (underexposed).")
    elif mean > BRIGHT_MEAN:
        warnings.append("Image is very bright (overexposed).")

    sharpness = cv2.Laplacian(img[:, :, 1], cv2.CV_64F)[retina].var()
    if sharpness < BLUR_THRESHOLD:
        warnings.append("Image looks blurry. Small lesions may not be visible.")

    return warnings
