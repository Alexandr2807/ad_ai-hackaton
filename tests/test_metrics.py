import csv
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from evaluate import evaluate, load_groups, parser, prediction
from src.metrics import score_record, summarize


class MetricsTest(unittest.TestCase):
    def test_all_small_masks(self):
        def ratio(a, b):
            return a / b if b else None

        for p, t in product(range(16), repeat=2):
            pred, truth = ({i for i in range(4) if x & (1 << i)} for x in (p, t))
            stacks = [np.array([i in s for i in range(4)]).reshape(1, 2, 2)
                      for s in (pred, truth)]
            hits = len(pred & truth)
            expected = dict(dice=ratio(2 * hits, len(pred) + len(truth)),
                            iou=ratio(hits, len(pred | truth)),
                            precision=ratio(hits, len(pred)), recall=ratio(hits, len(truth)))
            self.assertEqual(score_record(*stacks), expected, (p, t))

    def test_pooled_counts(self):
        truth = np.array([[[1, 1]], [[1, 0]]], bool)
        pred = np.array([[[1, 1]], [[0, 0]]], bool)
        self.assertEqual(score_record(pred, truth)["dice"], 4/5)

    def test_bad_stack(self):
        truth = np.zeros((2, 3, 4), bool)
        for mask in (truth[:1], truth[0], truth.astype("uint8"), truth[:, :, :1]):
            with self.assertRaises(ValueError):
                score_record(mask, truth)

    def test_equal_record_weights(self):
        full = np.ones((3, 4, 4), bool)
        empty = np.zeros((1, 4, 4), bool)
        stats = summarize([score_record(full, full), score_record(empty, full[:1]),
                           score_record(empty, empty)])
        self.assertEqual(stats["dice"], 0.5)
        self.assertEqual(stats["dice_n"], 2)
        self.assertEqual(stats["precision_n"], 1)


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.groups = load_groups(Path("splits.csv"))
        self.truth = np.array([[[0, 1, 1, 0, 0]], [[0, 0, 1, 0, 0]]], np.uint8)

    def args(self, split, *extra):
        return parser().parse_args(["--data", str(self.base), "--splits", "splits.csv",
                                    "--split", split, "--output", str(self.base / split), *extra])

    def write(self, name, array):
        path = self.base / name
        path.parent.mkdir(exist_ok=True, parents=True)
        tifffile.imwrite(path, array, photometric="minisblack")

    def test_pilot_tiff_and_no_overwrite(self):
        args = self.args("pilot", "--predictions", str(self.base))
        with self.assertRaises(ValueError):
            evaluate(args)
        for rid in self.groups["dev"][:2]:
            self.write(f"{rid}/mask.tif", self.truth)
            self.write(f"M0/{rid}.tif", self.truth)
            self.write(f"M1/{rid}.tif", 1 - self.truth)
        evaluate(args)
        with (args.output / "summary.csv").open() as stream:
            self.assertEqual([float(r["dice"]) for r in csv.DictReader(stream)], [1, 0])
        with self.assertRaises(FileExistsError):
            evaluate(args)

    def test_invalid_prediction(self):
        self.write("bad.tif", self.truth * 255)
        with self.assertRaises(ValueError):
            prediction(self.base / "bad.tif")

    def test_repeated_id(self):
        path = self.base / "bad.csv"
        path.write_text(Path("splits.csv").read_text() + "\nS0002,val\n")
        with self.assertRaises(ValueError):
            load_groups(path)

    def test_val_requires_dev(self):
        with self.assertRaises(ValueError):
            evaluate(self.args("val"))

    def test_locked_choice(self):
        path = self.base / "configs.json"
        path.write_text(json.dumps({"M0": {"threshold": 0}, "M1": {"threshold": 1}}))
        with patch("evaluate.read_masks", return_value=self.truth.astype(bool)), \
             patch("evaluate.read_stack", return_value=self.truth), \
             patch("src.segment.segment", side_effect=lambda frame, c: frame >= c["threshold"]):
            dev = evaluate(self.args("dev", "--configs", str(path)))
            self.assertEqual(dev["selected"], "M1")
            with patch("evaluate.read_masks", return_value=~self.truth.astype(bool)):
                val = evaluate(self.args("val", "--fixed", str(self.base / "dev/run.json")))
                self.assertEqual(val["selected"], "M1")
            with (self.base / "val/comparison.csv").open() as file:
                self.assertEqual(next(csv.DictReader(file))["losses"], "18")

    def test_tie(self):
        with patch("evaluate.read_masks", return_value=self.truth.astype(bool)), \
             patch("evaluate.prediction", return_value=self.truth.astype(bool)), \
             patch.object(Path, "is_file", return_value=True):
            result = evaluate(self.args("dev", "--predictions", str(self.base)))
        self.assertEqual(result["selected"], "M0")
