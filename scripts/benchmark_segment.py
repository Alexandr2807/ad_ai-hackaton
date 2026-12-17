"""Run from the project root with python -m scripts.benchmark_segment."""

import csv
import json
from pathlib import Path
from time import perf_counter

from src.data_io import read_stack

from src.segment import segment


def train_sample():
    selected = {}
    with open("splits.csv", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] == "train":
                cell = row["cell_density"], row["cell_snr"]
                sid = row["record_id"]
                selected[cell] = min(sid, selected.get(cell, sid))
    ids = sorted(selected.values())
    if len(set(ids)) != 9 or len(ids) != 9 or "S0002" not in ids:
        raise ValueError("Expected nine distinct train records including S0002")
    return ids


def main():
    configs = {name: json.loads(Path(f"configs/{name}.json").read_text())
               for name in ("m0", "m1_15", "m1_30")}
    elapsed = dict.fromkeys(configs, 0.0)
    count = 0
    for sid in train_sample():
        stack = read_stack(sid)
        print(sid, stack.shape, stack.dtype)
        if sid == "S0002":
            for i in (0, 14, 29):
                masks = [segment(stack[i], cfg) for cfg in configs.values()]
                print(i, [int(m.sum()) for m in masks], "M1 xor", (masks[1] ^ masks[2]).sum())
        for name, cfg in configs.items():
            segment(stack[0], cfg)
            for frame in stack:
                start = perf_counter()
                mask = segment(frame, cfg)
                elapsed[name] += perf_counter() - start
                del mask
        count += len(stack)
        del stack
    if count != 270:
        raise ValueError(f"Expected 270 frames, got {count}")
    for name, seconds in elapsed.items():
        print(name, configs[name], count, seconds * 1000 / count, "ms/frame")


if __name__ == "__main__":
    main()
