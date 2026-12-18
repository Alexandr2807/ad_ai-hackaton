import csv

import numpy as np
import pytest
import tifffile

from analyze_real import analyze, measurements
from src.data_io import REAL


def test_diagonal_and_empty():
    frames = np.full((2, 4, 4), 450, dtype=np.uint16)
    masks = np.zeros_like(frames, dtype=np.uint8)
    masks[0] = np.eye(4, dtype=np.uint8)
    a, b = measurements(frames, masks)
    assert a["components"] == a["components_le10"] == 1
    assert a["area_pct"] == 25 and a["pixels_le10"] == 4
    assert a["mean_intensity"] == a["p99"] == 450
    assert a["delta_px"] is None and b["delta_px"] == -4
    assert b["components"] == b["area_px"] == 0


def test_size_boundary():
    frames = np.zeros((1, 3, 11), dtype=np.uint16)
    masks = np.zeros_like(frames, dtype=bool)
    masks[0, 0, :10] = True
    masks[0, 2] = True
    row, = measurements(frames, masks)
    assert row["components"] == 2
    assert row["components_le10"] == 1 and row["pixels_le10"] == 10
    assert row["area_px"] == 21


def test_invalid_input():
    frames = np.zeros((2, 3, 3), dtype=np.uint16)
    for bad in (frames[:1].astype(bool), np.full(frames.shape, 255, dtype=np.uint8)):
        with pytest.raises(ValueError):
            measurements(frames, bad)


def test_export(tmp_path):
    pred = tmp_path / "pred"
    pred.mkdir()
    out = tmp_path / "out"
    frames = np.arange(60, dtype=np.uint16).reshape(3, 4, 5)
    for folder, stack in ((tmp_path, frames), (pred, (frames >= 20).astype(np.uint8))):
        tifffile.imwrite(folder / REAL, stack, photometric="minisblack")
    analyze(tmp_path, pred, out)
    with (out / "per_frame.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["delta_px"] for r in rows] == ["", "20", "0"]
    assert (out / "dynamics.png").read_bytes().startswith(b"\x89PNG")
