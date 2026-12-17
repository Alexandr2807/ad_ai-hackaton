"""List control inputs without reading annotation files or running segmentation."""
import argparse
import csv
from pathlib import Path

from prepare_data import save, require
from src.data_io import read_tiff


def inventory(folder):
    paths = sorted(p for p in folder.rglob("*") if p.is_file()
                   and p.suffix.lower() in {".tif", ".tiff"}
                   and p.stem.lower() not in {"mask", "centerline"})
    require(paths, "No TIFF inputs")
    rows = []
    for path in paths:
        rid = path.parent.name if path.stem.lower() == "stack" else path.stem
        x = read_tiff(path)
        rows.append(dict(record_id=rid, frames=len(x), height=x.shape[1],
                         width=x.shape[2], dtype=str(x.dtype),
                         path=path.relative_to(folder).as_posix()))
    require(len({r["record_id"] for r in rows}) == len(rows), "Duplicate IDs")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--expected", type=Path, help="CSV: record_id,frames")
    args = parser.parse_args()
    rows = inventory(args.folder)
    if args.expected:
        with args.expected.open(encoding="utf-8-sig") as file:
            expected = [(r["record_id"], int(r["frames"])) for r in csv.DictReader(file)]
        actual = [(r["record_id"], r["frames"]) for r in rows]
        require(sorted(expected) == sorted(actual), f"Difference: {set(expected)^set(actual)}")
    Path("reports").mkdir(exist_ok=True)
    save("reports/control.csv", rows)
    print(len(rows), "records,", sum(r["frames"] for r in rows), "frames")
