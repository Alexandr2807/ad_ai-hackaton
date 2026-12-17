from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from src.evaluate import evaluate, parser, prediction, write_csv
from src.protocol import protocol, read_rows
from src.check_masks import validate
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
            expected = dict(dice=1 if not (pred or truth) else ratio(2 * hits, len(pred) + len(truth)),
                            iou=1 if not (pred or truth) else ratio(hits, len(pred | truth)),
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
        self.assertEqual(stats["dice"], 2/3)
        self.assertEqual(stats["dice_n"], 3)
        self.assertEqual(stats["precision_n"], 1)


    def test_acceptance_example(self):
        actual = np.array([[[True, True, True, False, False]]])
        predicted = np.array([[[False, True, True, True, True]]])
        self.assertEqual(score_record(predicted, actual),
                         dict(dice=4/7, iou=2/5, precision=1/2, recall=2/3))


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "Путь с пробелами"
        self.root.mkdir()
        split, index = [], []
        for i in range(72):
            rid = f"S{i+1:04}"
            group = ("train", "train", "validation", "test")[i % 4]
            split.append(dict(id=rid, split=group))
            index.append(dict(id=rid, cell_density=(20, 40, 60)[i//24],
                              cell_snr=(6, 12, 20)[(i//8)%3],
                              camera_regime=2017 if i<32 else 2020,
                              bg_inhomogeneity=1 if group == "train" else 3))
        self.split = self.root / "split.csv"
        self.index = self.root / "index.csv"
        write_csv(self.split, split)
        write_csv(self.index, index[::-1])
        self.configs = self.root / "variants.json"
        self.configs.write_text(json.dumps({"A0": {"threshold": 0}, "A1_15": {"threshold": 1},
                                            "A1_30": {"threshold": 2}}))
        self.mask = np.zeros((30, 5, 6), np.uint8)
        self.mask[:, 1, 2:5] = 1

    def args(self, split, *extra):
        config = (["--fixed", str(self.root / "validation/run.json")] if split == "test"
                  else ["--configs", str(self.configs)])
        return parser().parse_args(["--data", str(self.root), "--splits", str(self.split),
                                    "--index", str(self.index), "--split", split,
                                    "--output", str(self.root / split), *config, *extra])

    def write(self, name, array):
        path = self.root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        tifffile.imwrite(path, array, photometric="minisblack")

    def test_join_by_id_and_train_only(self):
        groups, meta, threshold = protocol(self.split, self.index)
        self.assertEqual(list(map(len, groups.values())), [36, 18, 18])
        self.assertEqual(threshold, 1)
        self.assertEqual(meta["S0001"]["background"], "low")
        self.assertEqual(meta["S0003"]["background"], "high")

    def test_duplicate(self):
        with self.split.open("a") as f:
            f.write("S0002,test\n")
        with self.assertRaises(ValueError):
            protocol(self.split, self.index)

    def test_wrong_cell(self):
        rows = read_rows(self.index)
        rows[0]["cell_snr"] = 6
        bad = self.root / "bad.csv"
        write_csv(bad, rows)
        with self.assertRaises(ValueError):
            protocol(self.split, bad)

    def test_pilot_tiff_and_no_overwrite(self):
        times = []
        for rid in ("S0001", "S0002"):
            self.write(f"{rid}/mask.tif", self.mask)
            self.write(f"{rid}/stack.tif", self.mask.astype("uint16"))
            for method in ("A0", "A1_15", "A1_30"):
                self.write(f"{method}/{rid}.tif", self.mask if method == "A0" else 1-self.mask)
                times.append(dict(record_id=rid, method=method, segment_ns=30000000))
        write_csv(self.root / "times.csv", times)
        args = self.args("pilot", "--predictions", str(self.root),
                         "--timings", str(self.root / "times.csv"))
        evaluate(args)
        summary = read_rows(args.output / "summary.csv")
        self.assertEqual([float(r["dice"]) for r in summary], [1, 0, 0])
        self.assertEqual(float(summary[0]["ms_per_frame"]), 1)
        records = read_rows(args.output / "per_record.csv")
        self.assertEqual(int(records[0]["tn"]), 810)
        self.assertEqual(float(records[1]["fp_per_million"]), 1e6)
        with self.assertRaises(FileExistsError):
            evaluate(args)

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            evaluate(self.args("pilot", "--predictions", str(self.root)))

    def test_invalid_prediction(self):
        self.write("bad.tif", self.mask * 255)
        with self.assertRaises(ValueError):
            prediction(self.root / "bad.tif")

    def test_locked_choice(self):
        with patch("src.evaluate.read_masks", return_value=self.mask.astype(bool)), \
             patch("src.evaluate.read_stack", return_value=self.mask.astype("uint16")), \
             patch("src.segment.segment", side_effect=lambda frame, c: frame >= c["threshold"]):
            result = evaluate(self.args("validation"))
            self.assertEqual(result["selected"], "A1_15")
            self.assertEqual(result["examples"], ["S0003", "S0035", "S0071"])
            with patch("src.evaluate.read_masks", return_value=~self.mask.astype(bool)):
                final = evaluate(self.args("test"))
                self.assertEqual(final["selected"], "A1_15")
                self.assertEqual(list(final["configs"]), ["A0", "A1_15"])
            folder = self.root / "test"
            self.assertEqual(len(read_rows(folder / "cells.csv")), 36)
            self.assertEqual(read_rows(folder / "summary.csv")[1]["losses"], "18")
            self.assertEqual(len(list(folder.glob("*.png"))), 4)
            with self.split.open("a") as file:
                file.write("\n")
            with self.assertRaises(ValueError):
                evaluate(self.args("test"))

    def test_tie(self):
        from src.protocol import select
        methods = [dict(method=m, split="validation", dice=.8) for m in ("A1_30", "A0", "A1_15")]
        self.assertEqual(select(methods), ("A0", "A1_15"))

    def test_control_pages(self):
        folder = self.root / "masks"
        inv = self.root / "inventory.csv"
        write_csv(inv, [dict(record_id="X", frames=30, height=5, width=6)])
        self.mask[0] = 0
        self.write("masks/X.tif", self.mask)
        ref = self.root / "ref.csv"
        write_csv(ref, validate(inv, folder))
        validate(inv, folder, ref)
        self.write("swapped/X.tif", self.mask[::-1])
        with self.assertRaises(ValueError):
            validate(inv, self.root / "swapped", ref)
        self.write("short/X.tif", self.mask[:29])
        with self.assertRaises(ValueError):
            validate(inv, self.root / "short")
        self.write("masks/extra.tif", self.mask)
        with self.assertRaises(ValueError):
            validate(inv, folder)

    def test_denies_unfrozen_test(self):
        args = self.args("test")
        args.fixed = None
        with self.assertRaises(ValueError):
            evaluate(args)

    def test_no_old_split(self):
        old = self.root / "splits.csv"
        write_csv(old, [dict(record_id=f"S{i+1:04}", split="dev" if i < 54 else "val")
                        for i in range(72)])
        with self.assertRaises(ValueError):
            protocol(old, self.index)

    def test_missing_frame(self):
        with patch("src.evaluate.read_masks", return_value=self.mask.astype(bool)), \
             patch("src.evaluate.read_stack", return_value=self.mask[:-1].astype("uint16")):
            with self.assertRaises(ValueError):
                evaluate(self.args("pilot"))

    def test_one_outlier(self):
        from src.protocol import contrasts
        values = contrasts([{"delta_dice": x} for x in (-0.1, 0.0, 0.7)])
        self.assertAlmostEqual(values["mean_delta"], .2)
        self.assertAlmostEqual(values["mean_without_best"], -.05)
        self.assertEqual(values["median_delta"], 0)

    def test_extra_winner_keeps_background_experiment(self):
        from src.protocol import select
        rows = [dict(method=m, split="validation", dice=d)
                for m, d in (("A0", .3), ("A1_15", .4), ("A1_30", .5), ("A2", .7))]
        self.assertEqual(select(rows), ("A2", "A1_30"))

    def test_reference_example_counts(self):
        from src.evaluate import row
        from src.metrics import frame_counts
        truth = np.array([[[1, 1, 1, 0, 0, 0]]], bool)
        pred = np.array([[[0, 1, 1, 1, 1, 0]]], bool)
        counts = frame_counts(pred, truth)
        self.assertEqual(counts.tolist(), [[2, 2, 1, 1]])
        self.assertAlmostEqual(row(counts[0])["fp_per_million"], 2e6/3)

    def test_training_data_are_not_validation(self):
        from src.protocol import select
        with self.assertRaises(ValueError):
            select([dict(method="A0", split="train", dice=1.0)])

    def test_metadata_disagreement(self):
        rows = read_rows(self.split)
        bad = self.root / "incorrect.csv"
        write_csv(bad, [dict(item, cell_density=999) for item in rows])
        with self.assertRaisesRegex(ValueError, "cell_density"):
            protocol(bad, self.index)

    def test_digest_across_git_checkouts(self):
        from src.evaluate import digest
        unix = self.root / "unix.csv"
        windows = self.root / "windows.csv"
        unix.write_bytes(b"id,split\nS0002,train\n")
        windows.write_bytes(b"id,split\r\nS0002,train\r\n")
        self.assertEqual(digest(unix), digest(windows))
        self.assertNotEqual(digest(unix), digest(self.split))

    def test_team_contract(self):
        from src.segment import segment
        args = parser().parse_args(["--data", "data", "--predictions", "predictions",
                                    "--splits", "split.csv", "--output", "results"])
        self.assertEqual(args.split, "pilot")
        configs = json.loads(Path("configs/variants.json").read_text())
        self.assertTrue({"A0", "A1_15", "A1_30"} <= configs.keys())
        for cfg in configs.values():
            mask = segment(self.mask[0].astype("uint16"), cfg)
            self.assertEqual(mask.shape, self.mask[0].shape)
            self.assertEqual(mask.dtype, bool)
