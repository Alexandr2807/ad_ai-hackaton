"""Track A evaluation. See README_METRICS.md."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess
from time import perf_counter_ns

import numpy as np
import tifffile

from .data_io import read_masks, read_stack, read_tiff
from .metrics import frame_counts, scores
from .protocol import aggregate, protocol, read_rows, select


def prediction(path):
    stack = read_tiff(path)
    if stack.dtype != np.uint8 or stack.max() > 1:
        raise ValueError(f"{path}: expected uint8 0/1")
    return stack.astype(bool)


def run_model(stack, config):
    from .segment import segment

    masks = np.empty(stack.shape, dtype=bool)
    elapsed = 0
    for index, frame in enumerate(stack):
        image = frame.copy()
        params = config.copy()
        start = perf_counter_ns()
        mask = segment(image, params)
        elapsed += perf_counter_ns() - start
        if mask.shape != frame.shape or mask.dtype != bool:
            raise ValueError(f"Frame {index}: expected matching boolean image")
        masks[index] = mask
    return masks, elapsed


def row(counts):
    tp, fp, fn, tn = map(int, counts)
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, **scores(tp, fp, fn, tn),
                fp_per_million=1e6*fp/(fp+tn) if fp+tn else None)


def check_inputs(args, ids, configs):
    if not isinstance(configs, dict) or "A0" not in configs:
        raise ValueError("A0 is required")
    if any(m.startswith(("A2", "A3")) for m in configs) and not any(
            m.startswith("A1") for m in configs):
        raise ValueError("Include A1 when comparing extensions")
    for name, cfg in configs.items():
        if (not re.fullmatch(r"A0|A[123](?:_[a-zA-Z0-9_-]+)?", name)
                or not isinstance(cfg, dict) or not cfg
                or cfg.get("method", name[:2]) != name[:2]):
            raise ValueError(f"Bad method/config {name}")
    expected = {(rid, method) for rid in ids for method in configs}
    times = {}
    if args.timings:
        if not args.predictions:
            raise ValueError("--timings is only for TIFF")
        for r in read_rows(args.timings):
            key = r["record_id"], r["method"]
            ns = int(r["segment_ns"])
            if key in times or ns < 0:
                raise ValueError(f"Duplicate or invalid timing: {key}")
            times[key] = ns
        if times.keys() != expected:
            raise ValueError("Timing log does not match required IDs and methods")
    if args.predictions:
        for rid, method in sorted(expected):
            path = args.predictions / method / (rid + ".tif")
            if not path.is_file():
                raise ValueError(f"Missing prediction: {path}")
    return times


def measure(args, ids, metadata, configs, times):
    records, frames, samples = [], [], {}
    for rid in ids:
        truth = read_masks(rid, args.data)
        stack = read_stack(rid, args.data)
        if stack.shape != truth.shape or stack.dtype != np.uint16 or len(stack) != 30:
            raise ValueError(f"{rid}: check input, annotation and frame 14")
        samples[rid] = (stack[14].copy(), truth[14].copy(), {})
        for method, config in configs.items():
            if args.predictions:
                pred = prediction(args.predictions / method / (rid + ".tif"))
                ns = times.get((rid, method))
            else:
                pred, ns = run_model(stack, config)
            if pred.shape != truth.shape:
                raise ValueError(f"{method}/{rid}: {pred.shape} vs {truth.shape}")
            counts = frame_counts(pred, truth)
            info = dict(split=args.split, record_id=rid, method=method)
            samples[rid][2][method] = pred[14].copy()
            records.append(dict(**info, **metadata[rid], frames=len(counts), segment_ns=ns,
                                parameters=json.dumps(config, sort_keys=True), **row(counts.sum(axis=0))))
            for index, values in enumerate(counts):
                frames.append(dict(**info, frame=index, **row(values)))
    base = {r["record_id"]: r["dice"] for r in records if r["method"] == "A0"}
    for record in records:
        record["delta_dice"] = record["dice"] - base[record["record_id"]]
    return records, frames, samples


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for item in rows:
            writer.writerow({k: "NA" if v is None else v for k, v in item.items()})


def digest(path):
    # Git may check out the same text with LF or CRLF on different machines.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def code_version():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "archive"


def evaluate(args):
    if args.index is None:
        args.index = args.data / "index.csv"
    if args.split != "test" and not args.configs:
        args.configs = Path("configs/variants.json")
    groups, metadata, threshold = protocol(args.splits, args.index)
    ids = groups["train"][:2] if args.split == "pilot" else groups[args.split]
    signature = dict(split_hash=digest(args.splits), index_hash=digest(args.index),
                     modules={name: digest(Path(__file__).with_name(name + ".py"))
                              for name in ("segment", "metrics", "data_io", "protocol", "evaluate")})
    selected = best_a1 = None
    if args.split == "test":
        if not args.fixed or args.configs:
            raise ValueError("Test requires --fixed validation/run.json only")
        previous = json.loads(args.fixed.read_text(encoding="utf-8"))
        if (previous.get("split") != "validation" or previous.get("signature") != signature
                or not previous.get("fixed")):
            raise ValueError("Need completed validation with same split, metadata and segment")
        configs = previous["fixed"]
        selected, best_a1 = previous["selected"], previous["best_a1"]
        if (set(configs) != {"A0", best_a1, selected}
                or any(previous["configs"][m] != cfg for m, cfg in configs.items())):
            raise ValueError("Invalid frozen methods")
    else:
        if args.fixed or not args.configs:
            raise ValueError("Specify --configs for pilot, train or validation")
        configs = json.loads(args.configs.read_text(encoding="utf-8-sig"))
    times = check_inputs(args, ids, configs)
    if args.output.exists() and any(p.name != ".gitkeep" for p in args.output.iterdir()):
        raise FileExistsError("Use a fresh output directory")
    start = perf_counter_ns()
    records, frames, samples = measure(args, ids, metadata, configs, times)
    measurement_ns = perf_counter_ns() - start
    summary, cells, conditions = aggregate(records, configs)
    run = dict(run_id=args.output.name, split=args.split, ids=ids, groups=groups,
               signature=signature, configs=configs, selected=selected, best_a1=best_a1,
               code_version=code_version(), background_threshold=threshold,
               measurement_ns=measurement_ns, split_file=args.splits.name,
               python=platform.python_version(), numpy=np.__version__, tifffile=tifffile.__version__,
               source="TIFF" if args.predictions else "segment", table="per_record.csv")
    if args.split == "validation" and any(m.startswith("A1") for m in configs):
        selected, best_a1 = select(summary)
        fixed = {m: configs[m] for m in ("A0", best_a1, selected)}
        run.update(selected=selected, best_a1=best_a1, fixed=fixed)
    if args.split == "pilot" and not args.predictions:
        run["estimated_validation_segment_seconds"] = sum(r["segment_ns"] for r in records)*9/1e9
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in dict(per_record=records, per_frame=frames, summary=summary,
                           cells=cells, conditions=conditions).items():
        write_csv(args.output / (name + ".csv"), rows)
    if best_a1:
        from .figures import differences, error_map, example_ids
        differences(records, best_a1, args.output / "dice_delta.png")
        run["examples"] = example_ids(records, best_a1)
        for rid in run["examples"]:
            image, truth, masks = samples[rid]
            shown = {m: masks[m] for m in ("A0", best_a1, selected)}
            error_map(image, truth, shown, rid, args.output / f"{rid}_14.png")
    with (args.output / "run.json").open("x", encoding="utf-8") as file:
        json.dump(run, file, ensure_ascii=False, indent=2, allow_nan=False)
    return run


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "splits", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--index", type=Path, help="Defaults to index.csv under --data")
    cli.add_argument("--predictions", type=Path, help="TIFF root, otherwise call segment")
    cli.add_argument("--timings", type=Path, help="CSV: record_id, method, segment_ns")
    cli.add_argument("--configs", type=Path, help="JSON mapping method labels to configs")
    cli.add_argument("--fixed", type=Path, help="run.json from validation")
    cli.add_argument("--split", choices=("pilot", "train", "validation", "test"), default="pilot")
    return cli


def main():
    result = evaluate(parser().parse_args())
    print("Selected:", result["selected"])


if __name__ == "__main__":
    main()
