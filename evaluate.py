"""Track A evaluation. See README_METRICS.md for inputs and examples."""
import argparse
import csv
import json
import re
from pathlib import Path
from statistics import mean
from time import perf_counter_ns

import numpy as np

from src.data_io import read_masks, read_stack, read_tiff
from src.metrics import frame_counts, scores, summarize


def load_groups(path):
    groups = {"dev": [], "val": []}
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            rid, group = row["record_id"], row["split"]
            if (group not in groups or rid in seen or
                    not re.fullmatch(r"S[0-9]{4}", rid or "")):
                raise ValueError(f"Bad or repeated ID/split: {rid}, {group}")
            groups[group].append(rid)
            seen.add(rid)
    if seen != {f"S{i:04}" for i in range(1, 73)} or len(groups["dev"]) != 54:
        raise ValueError("Expected S0001..S0072 split into 54 dev and 18 val records")
    return groups


def prediction(path):
    stack = read_tiff(path)
    if stack.dtype != np.uint8 or stack.max() > 1:
        raise ValueError(f"{path}: expected uint8 0/1")
    return stack.astype(bool)


def run_model(stack, config):
    from src.segment import segment

    masks = np.empty(stack.shape, dtype=bool)
    elapsed = 0
    for index, frame in enumerate(stack):
        image = frame.copy()
        start = perf_counter_ns()
        mask = segment(image, config.copy())
        elapsed += perf_counter_ns() - start
        if mask.shape != frame.shape or mask.dtype != bool:
            raise ValueError("segment must return a matching boolean image")
        masks[index] = mask
    return masks, elapsed


def row(counts):
    tp, fp, fn = map(int, counts)
    return dict(tp=tp, fp=fp, fn=fn, **scores(tp, fp, fn))


def measure(ids, data, predictions, configs):
    records, frames = [], []
    for rid in ids:
        truth = read_masks(rid, data)
        stack = read_stack(rid, data) if predictions is None else None
        for method, config in configs.items():
            if predictions is None:
                pred, ns = run_model(stack, config)
            else:
                pred = prediction(predictions / method / (rid + ".tif"))
                ns = None
            if pred.shape != truth.shape:
                raise ValueError(f"{method}/{rid}: {pred.shape} vs {truth.shape}")
            counts = frame_counts(pred, truth)
            info = dict(record_id=rid, method=method)
            records.append(dict(**info, frames=len(counts), segment_ns=ns,
                                **row(counts.sum(axis=0))))
            for index, values in enumerate(counts):
                frames.append(dict(**info, frame=index, **row(values)))
    return records, frames


def compare(records, methods):
    methods = list(methods)
    tables = {m: {r["record_id"]: r for r in records if r["method"] == m}
              for m in methods}
    summary, pairs = [], []
    for method, table in tables.items():
        rows = list(table.values())
        speed = None
        if rows[0]["segment_ns"] is not None:
            speed = sum(r["segment_ns"] for r in rows) / sum(r["frames"] for r in rows) / 1e6
        summary.append(dict(method=method, **summarize(rows), ms_per_frame=speed))
        if method == "M0":
            continue
        deltas = []
        for rid, record in table.items():
            base = tables["M0"][rid]["dice"]
            if base is not None and record["dice"] is not None:
                deltas.append(record["dice"] - base)
        pairs.append(dict(method=method, paired_n=len(deltas), excluded=len(rows)-len(deltas),
                          wins=sum(x > 0 for x in deltas), ties=deltas.count(0),
                          losses=sum(x < 0 for x in deltas),
                          mean_delta=mean(deltas) if deltas else None))
    return summary, pairs


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(args):
    groups = load_groups(args.splits)
    ids = groups["dev"][:2] if args.split == "pilot" else groups[args.split]
    if args.split == "val":
        if not args.fixed or args.configs:
            raise ValueError("Use --fixed dev/run.json for validation")
        dev = json.loads(args.fixed.read_text(encoding="utf-8"))
        if dev["split"] != "dev" or dev["groups"] != groups or not dev["selected"]:
            raise ValueError("Need a completed dev run with identical split")
        configs = dev["fixed"]
        selected = dev["selected"]
    else:
        if args.fixed:
            raise ValueError("--fixed is only for val")
        configs = (json.loads(args.configs.read_text(encoding="utf-8-sig"))
                   if args.configs else {"M0": None, "M1": None})
        selected = None
    if ("M0" not in configs or len(configs) < 2 or
            any(m != "M0" and not re.fullmatch(r"M1[\w.-]*", m) for m in configs)):
        raise ValueError("Expected M0 and at least one M1 variant")
    if args.predictions is None and not all(isinstance(c, dict) for c in configs.values()):
        raise ValueError("Supply --predictions or full method configurations")
    if args.predictions is not None:
        for method in configs:
            folder = args.predictions / method
            missing = [rid for rid in ids if not (folder / (rid + ".tif")).is_file()]
            if missing:
                raise ValueError(f"{method}: missing predictions for {missing}")
    records, frames = measure(ids, args.data, args.predictions, configs)
    summary, pairs = compare(records, configs)
    run = dict(split=args.split, groups=groups, configs=configs, selected=selected,
               source="TIFF" if args.predictions else "segment")
    if args.split == "dev" and not any(p["excluded"] for p in pairs):
        best = max(summary, key=lambda r: (r["dice"], r["method"] == "M0"))
        alt = max((r for r in summary if r["method"] != "M0"), key=lambda r: r["dice"])
        run.update(selected=best["method"], fixed={m: configs[m] for m in ("M0", alt["method"])})
    if args.split == "pilot" and args.predictions is None:
        run["estimated_dev_segment_seconds"] = sum(r["segment_ns"] for r in records) * 27 / 1e9
    examples = []
    for method in configs:
        for error in ("fp", "fn"):
            worst = max((r for r in frames if r["method"] == method), key=lambda r: r[error])
            if worst[error]:
                examples.append(dict(error=error, **worst))
    files = dict(per_record=records, per_frame=frames, summary=summary, comparison=pairs)
    if examples:
        files["examples"] = examples
    args.output.mkdir(parents=True, exist_ok=True)
    for name in [*(key + ".csv" for key in files), "examples.csv", "run.json"]:
        if (args.output / name).exists():
            raise FileExistsError("Use a fresh output directory")
    for name, rows in files.items():
        write_csv(args.output / (name + ".csv"), rows)
    with (args.output / "run.json").open("x", encoding="utf-8") as file:
        json.dump(run, file, ensure_ascii=False, indent=2)
    return run


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "splits", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--predictions", type=Path, help="TIFF root, otherwise call segment")
    cli.add_argument("--configs", type=Path, help="JSON mapping method labels to configs")
    cli.add_argument("--fixed", type=Path, help="run.json from dev")
    cli.add_argument("--split", choices=("pilot", "dev", "val"), default="dev")
    return cli


if __name__ == "__main__":
    result = evaluate(parser().parse_args())
    print("Selected:", result["selected"])
