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

    def test_disjoint_video_sets(self):
        self.mask(self.gt, "one/0.png", self.frame)
        self.mask(self.pred, "two/0.png", self.frame)
        with self.assertRaisesRegex(ValueError, "No matching videos"):
            benchmark([self.gt], [self.pred], strict=False, num_processes=1, verbose=False)
        self.assertFalse((self.pred / "results.csv").exists())
