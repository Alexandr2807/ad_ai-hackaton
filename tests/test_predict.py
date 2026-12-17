import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

from predict import predict
from src.data_io import read_tiff
from src.segment import segment


@pytest.mark.parametrize("count", [1, 3, 5])
def test_predict(tmp_path, count):
    source = tmp_path / "input" / "record"
    source.mkdir(parents=True)
    x = np.zeros((count, 25, 30), np.uint16)
    for i, frame in enumerate(x):
        frame[i+5] = 1000
    tifffile.imwrite(source / "stack.tif", x, photometric="minisblack")
    for name in ("mask", "centerline"):
        (source / f"{name}.tif").write_bytes(b"must not be read")
    cfg = json.loads(Path("configs/a1_15.json").read_text())
    out = tmp_path / "results"
    predict(source.parent, cfg, out)
    assert list(out.iterdir()) == [out / "record.tif"]
    y = read_tiff(out / "record.tif")
    assert y.dtype == np.uint8
    np.testing.assert_array_equal(y, [segment(frame, cfg) for frame in x])
    with pytest.raises(FileExistsError):
        predict(source.parent, cfg, out)


def test_duplicate_ids(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    for ext in ("tif", "tiff"):
        (source / f"sample.{ext}").touch()
    with pytest.raises(ValueError, match="Duplicate"):
        predict(source, {}, tmp_path / "out")
