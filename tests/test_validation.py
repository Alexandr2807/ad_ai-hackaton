"""Audit the published validation and test tables without loading data or running a model."""
import csv
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, median, stdev

import pytest


ROOT = Path(__file__).resolve().parents[1]
@pytest.fixture(params=["validation", "test"])
def run(request):
    path = ROOT / "results" / request.param / "run.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["split"] == request.param
    return data


COUNTS = ("tp", "fp", "fn", "tn")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def table(run, name, *keys):
    rows = read(ROOT / "results" / run["split"] / (name + ".csv"))
    result = {tuple(r[k] for k in keys): r for r in rows}
    assert len(result) == len(rows), f"Duplicate keys in {name}"
    assert all(r["split"] == run["split"] for r in rows)
    return result


def check(row, **expected):
    for key, value in expected.items():
        assert float(row[key]) == pytest.approx(value, rel=1e-10, abs=1e-12), (row, key)


def test_counts(run):
    methods = set(run["configs"])
    ids = {r["record_id"] for r in read(ROOT / "split.csv") if r["split"] == run["split"]}
    assert len(ids) == len(run["ids"]) == 18 and ids == set(run["ids"])
    assert methods == ({"A0", "A1_15", "A1_30"} if run["split"] == "validation" else {"A0", "A1_15"})
    frames = table(run, "per_frame", "record_id", "method", "frame")
    records = table(run, "per_record", "record_id", "method")
    assert set(records) == set(product(ids, methods))
    assert set(frames) == set(product(ids, methods, map(str, range(30))))
    for (rid, method), row in records.items():
        assert json.loads(row["parameters"]) == run["configs"][method]
        pages = [frames[rid, method, str(i)] for i in range(30)]
        for page in pages:
            counts = [int(page[k]) for k in COUNTS]
            assert min(counts) >= 0 and sum(counts) == 512 * 512
        totals = {k: sum(int(p[k]) for p in pages) for k in COUNTS}
        check(row, frames=30, **totals)
        tp, fp, fn, tn = (totals[k] for k in COUNTS)
        check(row, dice=2*tp/(2*tp+fp+fn), iou=tp/(tp+fp+fn),
              precision=tp/(tp+fp), recall=tp/(tp+fn), fp_per_million=1e6*fp/(fp+tn))


def test_summary_and_selection(run):
    methods = set(run["configs"])
    records = table(run, "per_record", "record_id", "method")
    summary = table(run, "summary", "method")
    assert set(summary) == {(m,) for m in methods}
    scores = {}
    for method in methods:
        rows = [records[i, method] for i in run["ids"]]
        dice = [float(r["dice"]) for r in rows]
        delta = [d - float(records[i, "A0"]["dice"]) for i, d in zip(run["ids"], dice)]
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
    winner = run["selected"]
    assert winner == run["best_a1"] == "A1_15"
    if run["split"] == "validation":
        assert winner == max(sorted(scores), key=scores.get)
        assert run["fixed"] == {m: run["configs"][m] for m in ("A0", winner)}
    else:
        source = ROOT / "results" / "validation" / "run.json"
        previous = json.loads(source.read_text(encoding="utf-8"))
        assert run["signature"] == previous["signature"]
        assert run["configs"] == previous["fixed"]
        assert run["selected"] == previous["selected"]
        assert set(run["ids"]).isdisjoint(previous["ids"])
        for name in ("config.json", "configs/final.json", "configs/a1_15.json"):
            assert json.loads((ROOT / name).read_text(encoding="utf-8")) == run["configs"][winner]
    ordered = sorted(run["ids"], key=lambda i: (float(records[i, winner]["dice"]), i))
    assert run["examples"] == [ordered[i] for i in (0, 8, 17)]


def test_groups(run):
    records = table(run, "per_record", "record_id", "method")
    cells = table(run, "cells", "record_id", "method")
    conditions = table(run, "conditions", "method", "factor", "category")
    groups = defaultdict(list)
    assert cells.keys() == records.keys()
    split = {r["record_id"]: r for r in read(ROOT / "split.csv")}
    for (rid, method), row in records.items():
        cell = cells[rid, method]
        assert cell["density"] == split[rid]["cell_density"]
        assert cell["snr"] == split[rid]["cell_snr"]
        check(cell, n=2, dice=float(row["dice"]), delta_dice=float(row["delta_dice"]))
        groups[method, "camera", "2017" if split[rid]["camera_regime"] == "2017" else "other"].append(row)
        low = float(row["bg_inhomogeneity"]) <= run["background_threshold"]
        groups[method, "background", "low" if low else "high"].append(row)
    assert groups.keys() == conditions.keys()
    for key, rows in groups.items():
        check(conditions[key], n=len(rows), mean_delta=mean(float(r["delta_dice"]) for r in rows))
        for field in ("dice", "recall", "iou", "precision", "fp_per_million"):
            check(conditions[key], **{field: mean(float(r[field]) for r in rows)})
