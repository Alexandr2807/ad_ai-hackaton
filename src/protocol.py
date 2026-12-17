"""Fixed track A split, matched comparisons and selection on validation only."""
import csv
from collections import Counter
from itertools import product
from math import isfinite
from statistics import mean, median

from .metrics import summarize


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def keyed(path):
    result = {}
    for row in read_rows(path):
        rid = row.get("id") or row.get("record_id")
        if not rid or rid in result or (row.get("record_id") and row["record_id"] != rid):
            raise ValueError(f"{path}: missing, conflicting or duplicate ID {rid}")
        result[rid] = row
    if set(result) != {f"S{i:04}" for i in range(1, 73)}:
        raise ValueError(f"{path}: expected exactly S0001..S0072")
    return result


def protocol(split_path, index_path):
    split, index = keyed(split_path), keyed(index_path)
    groups = {"train": [], "validation": [], "test": []}
    metadata = {}
    for rid in sorted(index):
        group = split[rid].get("split")
        if group not in groups:
            raise ValueError(f"{rid}: expected train, validation or test")
        groups[group].append(rid)
        item = index[rid]
        for field in ("cell_density", "cell_snr", "speed_regime", "camera_regime"):
            if field in split[rid] and split[rid][field] != item[field]:
                raise ValueError(f"{rid}: {field} differs from index.csv")
        bg = float(item["bg_inhomogeneity"])
        if not isfinite(bg) or not item["camera_regime"]:
            raise ValueError(f"{rid}: invalid metadata")
        metadata[rid] = dict(cell_density=int(item["cell_density"]), cell_snr=int(item["cell_snr"]),
                             camera_regime=item["camera_regime"], bg_inhomogeneity=bg)
    cells = list(product((20, 40, 60), (6, 12, 20)))
    for group, ids in groups.items():
        counts = Counter((metadata[i]["cell_density"], metadata[i]["cell_snr"]) for i in ids)
        if counts != {key: 4 if group == "train" else 2 for key in cells}:
            raise ValueError(f"{group}: expected 4/2/2 per density and SNR cell")
    threshold = median(metadata[i]["bg_inhomogeneity"] for i in groups["train"])
    for item in metadata.values():
        item["background"] = "low" if item["bg_inhomogeneity"] <= threshold else "high"
        item["camera"] = "2017" if item["camera_regime"] == "2017" else "other"
    return groups, metadata, threshold


def average(values):
    defined = [x for x in values if x is not None]
    return mean(defined) if defined else None


def contrasts(rows):
    delta = [r["delta_dice"] for r in rows]
    return dict(n=len(rows), wins=sum(d > 0 for d in delta), ties=delta.count(0),
                losses=sum(d < 0 for d in delta), mean_delta=mean(delta),
                median_delta=median(delta),
                mean_without_best=(sum(delta) - max(delta)) / (len(rows)-1) if len(rows)>1 else None)


def aggregate(records, methods):
    summary, cells, conditions = [], [], []
    for method in methods:
        rows = [r for r in records if r["method"] == method]
        info = dict(split=rows[0]["split"], method=method)
        times = [r["segment_ns"] for r in rows]
        ms = None if None in times else sum(times) / sum(r["frames"] for r in rows) / 1e6
        summary.append(dict(**info, **summarize(rows), **contrasts(rows), ms_per_frame=ms))
        for density, snr in sorted({(r["cell_density"], r["cell_snr"]) for r in rows}):
            cell = [r for r in rows if (r["cell_density"], r["cell_snr"]) == (density, snr)]
            for r in cell:
                cells.append(dict(**info, density=density, snr=snr, n=len(cell),
                                  record_id=r["record_id"], dice=r["dice"],
                                  delta_dice=r["delta_dice"]))
        for field, categories in (("background", ("low", "high")), ("camera", ("2017", "other"))):
            for category in categories:
                group = [r for r in rows if r[field] == category]
                rates = [r["fp_per_million"] for r in group]
                conditions.append(dict(**info, factor=field, category=category, n=len(group),
                                       fp_per_million=average(rates),
                                       fp_rate_n=sum(x is not None for x in rates),
                                       mean_delta=average(r["delta_dice"] for r in group),
                                       **summarize(group)))
    return summary, cells, conditions


def select(summary):
    if any(row["split"] != "validation" for row in summary):
        raise ValueError("Selection only on validation")
    # Prefer the simpler family, then deterministic label order within a family.
    ordered = sorted(summary, key=lambda row: (-row["dice"], row["method"]))
    winner = ordered[0]["method"]
    best_a1 = next(row["method"] for row in ordered if row["method"].startswith("A1"))
    return winner, best_a1
