import csv
from pathlib import Path

import numpy as np
import tifffile

from src.data_io import read_pair, read_frame


def export():
    with open("splits.csv") as f:
        dev = {r["record_id"] for r in csv.DictReader(f) if r["split"] == "train"}
    out = Path("data/examples")
    out.mkdir(exist_ok=True)
    for rid in ["S0002", "S0014", "S0067", "S0006", "S0054"]:
        if rid not in dev:
            raise ValueError(rid)
        x, m = read_pair(rid, 0)
        folder = out / rid
        folder.mkdir(exist_ok=True)
        tifffile.imwrite(folder/"stack.tif", x)
        tifffile.imwrite(folder/"mask.tif", m.astype(np.uint8))
    for i in [0, 14, 29]:
        tifffile.imwrite(out/f"real_{i:02}.tif", read_frame("real", i))


if __name__ == "__main__":
    export()
