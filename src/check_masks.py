"""Check internal uint8 0/1 TIFF outputs against the team's input inventory."""
import argparse
import hashlib
from pathlib import Path

from .evaluate import prediction, write_csv
from .protocol import read_rows


def validate(inventory, directory, reference=None):
    expected = {}
    for item in read_rows(inventory):
        rid = item["record_id"]
        shape = tuple(int(item[k]) for k in ("frames", "height", "width"))
        if not rid or rid in expected or min(shape) <= 0:
            raise ValueError(f"Bad or repeated ID: {rid}")
        expected[rid + ".tif"] = shape
    actual = {p.name for p in directory.iterdir()}
    if not expected or actual != expected.keys():
        raise ValueError(f"Missing: {expected.keys()-actual}, extra: {actual-expected.keys()}")
    report = []
    for name, shape in expected.items():
        path = directory / name
        stack = prediction(path)
        if stack.shape != shape:
            raise ValueError(f"{name}: expected {shape}, got {stack.shape}")
        for i, mask in enumerate(stack):
            report.append(dict(filename=name, frame=i, height=shape[1], width=shape[2],
                               positive_pixels=int(mask.sum()),
                               sha256=hashlib.sha256(mask.tobytes()).hexdigest()))
    if reference:
        previous = read_rows(reference)
        current = [(r["filename"], str(r["frame"]), r["sha256"]) for r in report]
        if current != [(r["filename"], r["frame"], r["sha256"]) for r in previous]:
            raise ValueError("Page sequence or contents differ from the reference run")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("inventory", "masks", "report"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--reference", type=Path)
    args = cli.parse_args()
    rows = validate(args.inventory, args.masks, args.reference)
    write_csv(args.report, rows)
    print("Checked frames:", len(rows))
