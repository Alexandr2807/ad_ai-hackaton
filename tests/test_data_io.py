import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import tifffile

from prepare_data import make_split
from src.data_io import read_frame, read_mask, read_pair, read_stack, read_tiff


class TestData(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "S0001"
        self.folder.mkdir()
        self.x = np.arange(60, dtype=np.uint16).reshape(2, 5, 6)
        self.write("stack", self.x)

    def write(self, name, a):
        tifffile.imwrite(self.folder / (name+".tif"), a, photometric="minisblack")

    def test_input_only(self):
        np.testing.assert_array_equal(read_stack("S0001", self.root), self.x)
        self.write("mask", self.x)
        np.testing.assert_array_equal(read_frame("S0001", 1, self.root), self.x[1])
        with self.assertRaises(ValueError):
            read_mask("S0001", 1, self.root)

    def test_mask_only(self):
        (self.folder/"stack.tif").unlink()
        self.write("mask", (self.x > 20).astype("uint8"))
        with self.assertRaises(FileNotFoundError):
            read_stack("S0001", self.root)

    def test_indices(self):
        self.write("mask", (self.x > 40).astype("uint8"))
        x, m = read_pair("S0001", 1, self.root)
        self.assertEqual(m.dtype, bool)
        np.testing.assert_array_equal(m, x > 40)
        for i in [-1, 2, 0.5]:
            with self.assertRaises(IndexError):
                read_frame("S0001", i, self.root)

    def test_mismatch(self):
        self.write("mask", np.zeros((5, 6), dtype="uint8"))
        with self.assertRaises(ValueError):
            read_pair("S0001", 0, self.root)

    def test_rgb(self):
        path = self.root / "rgb.tif"
        tifffile.imwrite(path, np.zeros((5, 6, 3), dtype="uint8"), photometric="rgb")
        with self.assertRaises(ValueError):
            read_tiff(path)

    def test_real_has_no_mask(self):
        with self.assertRaises(ValueError):
            read_mask("real", 0, self.root)

    def test_split(self):
        import collections
        with open("splits.csv") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["record_id"] for r in rows], [f"S{i:04}" for i in range(1,73)])
        cells = collections.defaultdict(collections.Counter)
        for r in rows:
            cells[r["cell_density"], r["cell_snr"]][r["split"]] += 1
        self.assertEqual(len(cells), 9)
        for counts in cells.values():
            self.assertEqual(counts, {"train": 4, "validation": 2, "test": 2})
        meta = [dict(r, id=r["record_id"], seed=i) for i,r in enumerate(rows)]
        self.assertEqual(make_split(meta[::-1]), {r["id"]:r["split"] for r in meta})
        with self.assertRaises(ValueError):
            make_split(meta[:-1]+meta[:1])

    @unittest.skipUnless(Path("data/S0002.zip").exists(), "Download data first")
    def test_release(self):
        x, mask = read_pair("S0002", 0)
        self.assertEqual((x.min(), x.max(), mask.sum()), (82, 662, 4018))
        self.assertEqual(read_stack("real").shape, (30,512,512))
