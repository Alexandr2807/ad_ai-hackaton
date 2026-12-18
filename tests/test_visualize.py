import numpy as np
import pytest
import tifffile
from PIL import Image

from src.data_io import REAL
from src.visualize import binary, display_range, render
from visualize import visualize


def write(path, stack):
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, stack, photometric="minisblack", metadata={"axes": "TYX"})


def test_real_and_synthetic(tmp_path):
    data, pred, output = (tmp_path / name for name in ("data", "pred", "out"))
    stack = np.arange(30 * 9 * 9, dtype=np.uint16).reshape(30, 9, 9)
    mask = (stack % 5 == 0).astype(np.uint8)
    write(data / REAL, stack)
    write(pred / REAL, mask)
    write(data / "S0001/stack.tif", stack)
    write(data / "S0001/mask.tif", mask)
    write(pred / "S0001.tif", mask)
    visualize(data, pred, output)
    assert {p.name for p in output.iterdir()} == {
        "real_neighbors.png", "real_overview.png", "S0001_14.png"}
    for path in output.iterdir():
        with Image.open(path) as image:
            assert image.format == "PNG"
            image.verify()


def test_common_range_and_frame_selection(tmp_path, monkeypatch):
    frames = np.arange(30 * 8 * 8, dtype=np.uint16).reshape(30, 8, 8)
    write(tmp_path / REAL, frames)
    write(tmp_path / "pred" / REAL, (frames > 800).astype(np.uint8))
    calls = []

    def capture(images, masks, indices, output, limits):
        calls.append((list(indices), limits))

    monkeypatch.setattr("visualize.render_real", capture)
    visualize(tmp_path, tmp_path / "pred", tmp_path / "out")
    limits = display_range(frames)
    assert calls == [([0, 14, 29], limits), ([13, 14, 15], limits)]
    assert limits[1] > 255


@pytest.mark.parametrize("mask", [
    np.full((2, 2), 255, dtype=np.uint8),
    np.zeros((2, 2), dtype=float),
    np.zeros((2, 3), dtype=bool),
])
def test_bad_mask(mask):
    with pytest.raises(ValueError):
        binary(mask, (2, 2))


def test_constant_frame(tmp_path):
    frame = np.full((8, 8), 500, dtype=np.uint16)
    assert display_range(frame) == (500, 501)
    render(frame, frame > 500, tmp_path / "one.png")
    assert (tmp_path / "one.png").is_file()


def test_no_predictions(tmp_path):
    with pytest.raises(ValueError, match="TIFF"):
        visualize(tmp_path, tmp_path, tmp_path)
