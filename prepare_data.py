"""Verify the Zenodo release, fix the split and report development data."""
import csv
import random
from collections import Counter, defaultdict
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from src.data_io import read_tiff, read_stack, read_masks, REAL

DATA = Path("data")
OUT = Path("reports")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def make_split(index):
    groups = defaultdict(list)
    for r in index:
        groups[r["cell_density"], r["cell_snr"]].append(r["id"])
    require(len(groups) == 9 and all(len(g) == 8 for g in groups.values()), "grid")
    require(len({r["id"] for r in index}) == len({r["seed"] for r in index}) == 72, "IDs")
    rng = random.Random(42)
    # Balance acquisition and motion regimes using metadata only.
    best = float("inf")
    for _ in range(2000):
        trial = {}
        for key in sorted(groups):
            ids = sorted(groups[key])
            rng.shuffle(ids)
            trial.update(zip(ids, ["train"]*4 + ["validation"]*2 + ["test"]*2))
        loss = 0
        for field in ("camera_regime", "speed_regime"):
            totals = Counter(r[field] for r in index)
            counts = Counter((trial[r["id"]], r[field]) for r in index)
            for name, frac in (("train", .5), ("validation", .25), ("test", .25)):
                loss += sum((counts[name, k] - frac*v)**2 for k, v in totals.items())
        if loss < best:
            best, result = loss, trial
    return result


def save(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def inspect_record(rid, split, meta):
    with ZipFile(DATA / (rid + ".zip")) as z:
        ann = json.loads(z.read(rid + "/annotation.json"))
        raw = z.read(rid + "/stack.tif")
        require(ann["sequence_id"] == rid and ann["source_relpath"] == "stack.tif"
                and hashlib.sha256(raw).hexdigest() == ann["source_sha256"], rid)
        center = read_tiff(BytesIO(z.read(rid + "/centerline.tif"))).astype(bool)
    x, mask = read_stack(rid), read_masks(rid)
    require(x.shape == mask.shape == center.shape == (30, 512, 512)
            == (ann["n_frames"], *ann["shape"]) and x.dtype == np.uint16, rid)
    require(not (center & ~mask).any(), rid + ": centerline outside mask")
    # Match each TIFF page against the independently indexed point table.
    with ZipFile(DATA / (rid + ".zip")) as z:
        points = np.loadtxt(BytesIO(z.read(rid + "/tracks.csv")), delimiter=",",
                            skiprows=1, usecols=(1, 3, 4))
    t, y, col = np.rint(points).astype(int).T
    inside = (0 <= y) & (y < 512) & (0 <= col) & (col < 512)
    require(set(t[inside]) == set(range(30)) and
            mask[t[inside], y[inside], col[inside]].all(), rid + ": tracks mismatch")
    row = dict(record_id=rid, split=split, frames=len(x), height=512, width=512,
               dtype=str(x.dtype), minimum=int(x.min()), maximum=int(x.max()),
               mask_values="0|1" if mask.any() and not mask.all() else str(int(mask.flat[0])))
    if split != "train":
        return row, None
    stats = dict(record_id=rid, mean=round(x.mean(), 4), std=round(x.std(), 4),
                 positive_pixels=int(mask.sum()), foreground_pct=round(100*mask.mean(), 5),
                 signal=round(x[mask].mean(), 4), background=round(x[~mask].mean(), 4),
                 snr=meta["snr"], bg_inhomogeneity=meta["bg_inhomogeneity"],
                 density_mean=meta["density_mean"])
    return row, stats


def main():
    OUT.mkdir(exist_ok=True)
    with (DATA / "index.csv").open() as f:
        rows = list(csv.DictReader(f))
    split = make_split(rows)
    require({p.stem for p in DATA.glob("*.zip")} == set(split), "Archive list mismatch")
    sums = {name: h for h, name in (line.split() for line in
            (DATA / "SHA256SUMS.txt").read_text().splitlines() if line.strip())}
    for name in ["index.csv", *(i+".zip" for i in split)]:
        require(hashlib.sha256((DATA/name).read_bytes()).hexdigest() == sums[name], name)
    require(not any((DATA/i).exists() for i in split), "Audit requires original ZIPs only")
    inventory, dev = [], []
    for r in sorted(rows, key=lambda a: a["id"]):
        rid = r["id"]
        row, stats = inspect_record(rid, split[rid], r)
        inventory.append(row)
        if stats:
            dev.append(stats)
    real = read_stack("real")
    require(real.shape == (30,512,512) and real.dtype == np.uint16 and
            hashlib.md5((DATA/REAL).read_bytes()).hexdigest() ==
            json.loads(Path("sources.json").read_text())[REAL][1], REAL)
    inventory.append(dict(record_id="real", split="real", frames=len(real),
                          height=512, width=512, dtype=str(real.dtype),
                          minimum=real.min(), maximum=real.max(), mask_values=""))
    save("splits.csv", [dict(record_id=r["id"], split=split[r["id"]],
                             cell_density=r["cell_density"], cell_snr=r["cell_snr"],
                             camera_regime=r["camera_regime"], speed_regime=r["speed_regime"])
                        for r in sorted(rows, key=lambda a: a["id"])])
    save(OUT/"inventory.csv", inventory)
    save(OUT/"development.csv", dev)
    print("Verified 72 synthetic sequences and 1 real sequence")


if __name__ == "__main__":
    main()
