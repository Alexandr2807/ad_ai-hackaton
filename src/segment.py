"""Single-frame segmentation of bright filaments."""

import math

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.filters import threshold_otsu


def segment(frame: np.ndarray, config: dict) -> np.ndarray:
    """Return a boolean mask for a 2-D uint16 image. Gaussian scales are in pixels."""
    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint16:
        raise TypeError("frame must be a uint16 ndarray")
    if frame.ndim != 2 or not frame.size:
        raise ValueError("frame must be nonempty and 2-D")
    if not isinstance(config, dict):
        raise TypeError("config must be a dict")
    method = config.get("method")
    if method in ("M0", "M1"):
        method = "A" + method[1]
    if method not in ("A0", "A1"):
        raise ValueError("method must be A0 or A1")
    scales = ["smooth_sigma"] if method == "A0" and "background_sigma" not in config else ["smooth_sigma", "background_sigma"]
    if type(config.get("invert")) is not bool:
        raise ValueError("config.invert must be boolean")
    if set(config) != {"method", "invert", *scales}:
        raise ValueError(f"{method} requires exactly method, invert, {', '.join(scales)}")
    for key in scales:
        value = config[key]
        if type(value) not in (int, float) or not 0 < value < math.inf:
            raise ValueError(f"{key} must be a finite positive number")
    if method == "A1" and config["background_sigma"] <= config["smooth_sigma"]:
        raise ValueError("background_sigma must exceed smooth_sigma")
    if frame.min() == frame.max():
        return np.zeros(frame.shape, dtype=bool)

    image = gaussian_filter(frame.astype(np.float32), config["smooth_sigma"], mode="reflect")
    if config["invert"]:
        image = -image
    if method == "A1":
        image -= gaussian_filter(image, config["background_sigma"], mode="reflect")
    return image > threshold_otsu(image, nbins=256)
