import json
from pathlib import Path
import unittest

from src.segment import segment
from src.metrics import score_record
from src.visualize import render


class ScaffoldTest(unittest.TestCase):
    def test_imports(self):
        for function in (segment, score_record, render):
            self.assertTrue(callable(function))

    def test_config(self):
        config = json.loads(Path("config.json").read_text(encoding="utf-8"))
        self.assertIn(config["method"], ("A0", "A1"))
        self.assertIsInstance(config["invert"], bool)
        if config["method"] == "A1":
            self.assertGreater(config["background_sigma"], config["smooth_sigma"])
