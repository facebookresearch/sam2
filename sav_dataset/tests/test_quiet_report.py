import contextlib
import io
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from sav_dataset.utils.sav_benchmark import benchmark


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.gt = self.root / "gt"
        self.pred = self.root / "pred"
        self.frame = np.eye(8, dtype=np.uint8)

    def mask(self, root, name, array):
        filename = root / name
        filename.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(array).save(filename)

    def pair(self, name):
        for root in (self.gt, self.pred):
            self.mask(root, name, self.frame)

    def evaluate(self):
        return benchmark(
            [self.gt], [self.pred], num_processes=1,
            verbose=False, skip_first_and_last=False,
        )

    def test_quiet_mode_still_writes_results(self):
        self.pair("clip/0.png")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.evaluate()
        self.assertEqual(output.getvalue(), "")
        self.assertIn("Global score", (self.pred / "results.csv").read_text())
