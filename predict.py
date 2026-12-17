"""Batch inference from raw images only, with one binary TIFF per record."""
import json
from pathlib import Path
import re

import numpy as np
import tifffile

from src.cli import paths
from src.data_io import read_stack, read_tiff
from src.segment import segment


def inputs(source):
    files = sorted(source.rglob("*")) if source.is_dir() else [source]
    records = {}
    for path in files:
        if not path.is_file() or path.stem.lower() in {"mask", "centerline"}:
            continue
        if path.suffix.lower() in {".tif", ".tiff"}:
            rid = path.parent.name if path.stem.lower() == "stack" else path.stem
        elif re.fullmatch(r"S[0-9]{4}[.]zip", path.name):
            rid = path.stem
        else:
            continue
        if rid.casefold() in records:
            raise ValueError(f"Duplicate record ID: {rid}")
        records[rid.casefold()] = (rid, path)
    if not records:
        raise ValueError(f"No TIFF or Sxxxx.zip inputs in {source}")
    return records.values()


def predict(source: Path, config: dict, output: Path):
    source, output = source.resolve(), output.resolve()
    if output.is_relative_to(source):
        raise ValueError("Keep output outside the input directory")
    records = inputs(source)
    output.mkdir(parents=True, exist_ok=True)
    for rid, path in records:
        target = output / f"{rid}.tif"
        if target.exists():
            raise FileExistsError(target)
    for rid, path in records:
        target = output / f"{rid}.tif"
        frames = read_stack(rid, path.parent) if path.suffix == ".zip" else read_tiff(path)
        masks = np.empty(frames.shape, dtype=np.uint8)
        for index, frame in enumerate(frames):
            try:
                masks[index] = segment(frame, config)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{rid} frame {index}: {exc}") from exc
        tifffile.imwrite(target, masks, photometric="minisblack", metadata={"axes": "TYX"})
        saved = read_tiff(target)
        if saved.dtype != np.uint8 or not np.array_equal(saved, masks):
            raise ValueError(f"Failed TIFF verification: {target}")
        print(f"{rid}: {len(frames)} frames -> {target}")


if __name__ == "__main__":
    args = paths("Batch segmentation", "input", "config")
    predict(args.input, json.loads(args.config.read_text(encoding="utf-8-sig")), args.output)
