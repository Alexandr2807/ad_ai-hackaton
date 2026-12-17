"""Track A. Public indices are zero-based, arrays are (time, y, x)."""
from io import BytesIO
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import tifffile

REAL = "motility_assay_sequence_01.tif"


def read_tiff(source):
    """Read one grayscale TIFF stack, including a single-frame control."""
    with tifffile.TiffFile(source) as tif:
        series = tif.series[0]
        if len(tif.series) != 1 or series.axes not in ("YX", "TYX", "QYX", "IYX"):
            raise ValueError(f"Expected grayscale pages, got {series.axes}")
        a = series.asarray()
        if a.ndim == 2:
            a = a[None]
        if len(tif.pages) != len(a):
            raise ValueError("Page count mismatch")
        return a


def _load(record_id, root, mask):
    root = Path(root)
    if record_id == "real":
        if mask:
            raise ValueError("Real sequence has no ground truth")
        return read_tiff(root / REAL)
    if not re.fullmatch(r"S[0-9]{4}", record_id):
        raise ValueError("Invalid record_id")
    name = "mask.tif" if mask else "stack.tif"
    path = root / record_id / name
    if path.exists():
        a = read_tiff(path)
    else:
        with ZipFile(root / (record_id + ".zip")) as z:
            a = read_tiff(BytesIO(z.read(f"{record_id}/{name}")))
    if mask:
        if a.dtype != np.uint8 or a.max() > 1:
            raise ValueError(f"{record_id}: expected uint8 0/1")
        return a.astype(bool)
    return a


def read_stack(record_id, root="data"):
    """Read only inputs. Reuse this array when processing all frames."""
    return _load(record_id, root, False)


def read_masks(record_id, root="data"):
    return _load(record_id, root, True)


def _at(a, index):
    if not isinstance(index, (int, np.integer)) or not 0 <= index < len(a):
        raise IndexError(index)
    return a[index].copy()


def read_frame(record_id, index, root="data"):
    return _at(read_stack(record_id, root), index)


def read_mask(record_id, index, root="data"):
    return _at(read_masks(record_id, root), index)


def read_pair(record_id, index, root="data"):
    a, b = read_stack(record_id, root), read_masks(record_id, root)
    if a.shape != b.shape:
        raise ValueError(f"{record_id}: stack/mask mismatch")
    return _at(a, index), _at(b, index)
