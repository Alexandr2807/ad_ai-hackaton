"""Audit the published validation tables without loading data or running a model."""
import csv
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, median, stdev

import pytest


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "validation"
RUN = json.loads((OUT / "run.json").read_text(encoding="utf-8"))
METHODS = set(RUN["configs"])
COUNTS = ("tp", "fp", "fn", "tn")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def table(name, *keys):
    rows = read(OUT / (name + ".csv"))
    result = {tuple(r[k] for k in keys): r for r in rows}
    assert len(result) == len(rows), f"Duplicate keys in {name}"
    assert all(r["split"] == "validation" for r in rows)
    return result


def check(row, **expected):
    for key, value in expected.items():
        assert float(row[key]) == pytest.approx(value, rel=1e-10, abs=1e-12), (row, key)


def test_validation_counts():
    ids = {r["record_id"] for r in read(ROOT / "split.csv") if r["split"] == "validation"}
    assert len(ids) == len(RUN["ids"]) == 18 and ids == set(RUN["ids"])
    assert RUN["split"] == "validation" and METHODS == {"A0", "A1_15", "A1_30"}
    frames = table("per_frame", "record_id", "method", "frame")
    records = table("per_record", "record_id", "method")
    assert set(records) == set(product(ids, METHODS))
    assert set(frames) == set(product(ids, METHODS, map(str, range(30))))
    for (rid, method), row in records.items():
        assert json.loads(row["parameters"]) == RUN["configs"][method]
        pages = [frames[rid, method, str(i)] for i in range(30)]
        for page in pages:
            counts = [int(page[k]) for k in COUNTS]
            assert min(counts) >= 0 and sum(counts) == 512 * 512
        totals = {k: sum(int(p[k]) for p in pages) for k in COUNTS}
        check(row, frames=30, **totals)
        tp, fp, fn, tn = (totals[k] for k in COUNTS)
        check(row, dice=2*tp/(2*tp+fp+fn), iou=tp/(tp+fp+fn),
              precision=tp/(tp+fp), recall=tp/(tp+fn), fp_per_million=1e6*fp/(fp+tn))


def test_validation_summary_and_selection():
    records = table("per_record", "record_id", "method")
    summary = table("summary", "method")
    assert set(summary) == {(m,) for m in METHODS}
    scores = {}
    for method in METHODS:
        rows = [records[i, method] for i in RUN["ids"]]
        dice = [float(r["dice"]) for r in rows]
        delta = [d - float(records[i, "A0"]["dice"]) for i, d in zip(RUN["ids"], dice)]
        for row, diff in zip(rows, delta):
            check(row, delta_dice=diff)
        scores[method] = mean(dice)
        row = summary[method,]
        for key in ("dice", "iou", "precision", "recall"):
            check(row, **{key: mean(float(r[key]) for r in rows), key + "_n": 18})
        check(row, n=18, dice_sd=stdev(dice), mean_delta=mean(delta),
              median_delta=median(delta), mean_without_best=mean(sorted(delta)[:-1]),
              wins=sum(x > 0 for x in delta), ties=delta.count(0),
              losses=sum(x < 0 for x in delta),
              ms_per_frame=sum(int(r["segment_ns"]) for r in rows)/540e6)
    winner = max(sorted(scores), key=scores.get)
    assert RUN["selected"] == RUN["best_a1"] == winner == "A1_15"
    assert RUN["fixed"] == {m: RUN["configs"][m] for m in ("A0", winner)}
    ordered = sorted(RUN["ids"], key=lambda i: (float(records[i, winner]["dice"]), i))
    assert RUN["examples"] == [ordered[i] for i in (0, 8, 17)]


def test_validation_groups():
    records = table("per_record", "record_id", "method")
    cells = table("cells", "record_id", "method")
    conditions = table("conditions", "method", "factor", "category")
    groups = defaultdict(list)
    assert cells.keys() == records.keys()
    split = {r["record_id"]: r for r in read(ROOT / "split.csv")}
    for (rid, method), row in records.items():
        cell = cells[rid, method]
        assert cell["density"] == split[rid]["cell_density"]
        assert cell["snr"] == split[rid]["cell_snr"]
        check(cell, n=2, dice=float(row["dice"]), delta_dice=float(row["delta_dice"]))
        groups[method, "camera", "2017" if split[rid]["camera_regime"] == "2017" else "other"].append(row)
        low = float(row["bg_inhomogeneity"]) <= RUN["background_threshold"]
        groups[method, "background", "low" if low else "high"].append(row)
    assert groups.keys() == conditions.keys()
    for key, rows in groups.items():
        check(conditions[key], n=len(rows), mean_delta=mean(float(r["delta_dice"]) for r in rows))
        for field in ("dice", "recall", "iou", "precision", "fp_per_million"):
            check(conditions[key], **{field: mean(float(r[field]) for r in rows)})
