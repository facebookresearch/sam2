import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from sav_dataset.utils.sav_benchmark import VideoEvaluator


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

    def test_occluded_object_between_endpoints(self):
        for name in ("0.png", "1.png", "2.png"):
            self.pair("clip/001/" + name)
        for root in (self.gt, self.pred):
            self.mask(root, "clip/001/1.png", np.zeros_like(self.frame))
        evaluator = VideoEvaluator(self.gt, self.pred)
        self.assertEqual(evaluator("clip")[1:], ({"001": 100}, {"001": 100}))
        self.mask(self.pred, "clip/001/1.png", self.frame)
        self.assertEqual(evaluator("clip")[1:], ({"001": 0}, {"001": 0}))
