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

    def test_rgb_mask_reports_filename(self):
        self.pair("clip/0.png")
        self.mask(self.pred, "clip/0.png", np.stack([self.frame] * 3, axis=-1))
        with self.assertRaisesRegex(ValueError, "clip/0.png"):
            self.evaluate()
