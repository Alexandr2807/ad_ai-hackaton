import json
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d
from skimage.filters import threshold_otsu

from src.segment import segment

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(params=["a0", "a1_15", "a1_30"])
def config(request):
    return json.loads((CONFIGS / f"{request.param}.json").read_text())


@pytest.mark.parametrize("level", [0, 42000, 65535])
def test_constant(config, level):
    mask = segment(np.full((11, 17), level, np.uint16), config)
    assert mask.dtype == bool and mask.shape == (11, 17) and not mask.any()


@pytest.mark.parametrize("base,step,contrast", [(0, 0, 2000), (100, 2, 5000), (65515, 0, 20)])
def test_line(config, base, step, contrast):
    frame = np.tile(base + step * np.arange(93), (47, 1)).astype(np.uint16)
    frame[23, 8:-8] += contrast
    original = frame.copy()
    mask = segment(frame, config)
    assert mask.shape == frame.shape and mask.dtype == bool
    assert mask[23, 10:-10].all() and not mask[:5].any()
    np.testing.assert_array_equal(mask, segment(frame, config))
    np.testing.assert_array_equal(frame, original)


@pytest.mark.parametrize("scale", [15, 30])
def test_signed_residual(scale):
    frame = np.random.default_rng(42).integers(0, 65536, (73, 127), dtype=np.uint16)

    def smooth(x, sigma):
        vertical = gaussian_filter1d(x, sigma, axis=0, mode="reflect")
        return gaussian_filter1d(vertical, sigma, axis=1, mode="reflect")

    image = smooth(frame.astype(np.float32), 1)
    residual = image - smooth(image, scale)
    assert residual.min() < 0 < residual.max()
    expected = residual > threshold_otsu(residual, nbins=256)
    cfg = json.loads((CONFIGS / f"a1_{scale}.json").read_text())
    np.testing.assert_array_equal(segment(frame, cfg), expected)


@pytest.mark.parametrize("shape", [(0, 2), (2, 0), (3,), (1, 2, 3), ()])
def test_shape(shape):
    with pytest.raises(ValueError, match="frame"):
        segment(np.zeros(shape, np.uint16), {"invert": False, "method": "A0", "smooth_sigma": 1})


@pytest.mark.parametrize("frame", [None, [[1]], np.ones((3, 5)), np.zeros((2, 3), np.uint8)])
def test_type(frame):
    with pytest.raises(TypeError, match="uint16"):
        segment(frame, {"invert": False, "method": "A0", "smooth_sigma": 1})


@pytest.mark.parametrize("cfg", [
    None, {}, {"invert": False, "method": "unknown", "smooth_sigma": 1}, {"invert": False, "method": "A0"},
    {"invert": False, "method": "A1", "smooth_sigma": 1}, {"invert": False, "method": "A0", "smooth_sigma": 1, "unexpected": 15},
    {"invert": False, "method": "A1", "smooth_sigma": 1, "background_sigma": -1},
    *({"invert": False, "method": "A0", "smooth_sigma": x} for x in [True, "1", None, 0, np.inf, np.nan]),
])
def test_bad_config(cfg):
    with pytest.raises((ValueError, TypeError), match="method|sigma|config"):
        segment(np.zeros((3, 4), np.uint16), cfg)


@pytest.mark.parametrize("name", ["a0", "a1_15", "a1_30"])
def test_variants_and_legacy_names(name):
    config = json.loads((CONFIGS / f"{name}.json").read_text())
    variants = json.loads((CONFIGS / "variants.json").read_text())
    assert config == variants[name.upper()]
    frame = np.arange(1200, dtype=np.uint16).reshape(30, 40)
    legacy = dict(config, method=config["method"].replace("A", "M"))
    legacy.setdefault("background_sigma", 10)
    np.testing.assert_array_equal(segment(frame, config), segment(frame, legacy))
