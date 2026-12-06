import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from sav_dataset.utils.sav_benchmark import VideoEvaluator, _seg2bmap, benchmark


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

    def test_boundary_downsampling(self):
        boundary = _seg2bmap(self.frame)
        expected = np.zeros((4, 4), dtype=bool)
        y, x = np.nonzero(boundary)
        expected[y // 2, x // 2] = True
        np.testing.assert_array_equal(_seg2bmap(self.frame, 4, 4), expected)
        with self.assertRaises(ValueError):
            _seg2bmap(self.frame, 4, 6)

    def test_sidecars_in_mask_directories(self):
        for name in ("davis/0.png", "sav/001/0.png"):
            self.pair(name)
            (self.gt / name).with_name("notes.txt").touch()
        result = self.evaluate()
        self.assertEqual(result[0], [100])
        self.assertEqual(set(result[3][0]), {"sav", "davis"})

    def test_rgb_mask_reports_filename(self):
        self.pair("clip/0.png")
        self.mask(self.pred, "clip/0.png", np.stack([self.frame] * 3, axis=-1))
        with self.assertRaisesRegex(ValueError, "clip/0.png"):
            self.evaluate()

    def test_occluded_object_between_endpoints(self):
        for name in ("0.png", "1.png", "2.png"):
            self.pair("clip/001/" + name)
        for root in (self.gt, self.pred):
            self.mask(root, "clip/001/1.png", np.zeros_like(self.frame))
        evaluator = VideoEvaluator(self.gt, self.pred)
        self.assertEqual(evaluator("clip")[1:], ({"001": 100}, {"001": 100}))
        self.mask(self.pred, "clip/001/1.png", self.frame)
        self.assertEqual(evaluator("clip")[1:], ({"001": 0}, {"001": 0}))

    def test_wrapped_root_with_equal_entry_counts(self):
        self.mask(self.gt, "Annotations/clip/0.png", self.frame)
        self.mask(self.pred, "clip/0.png", self.frame)
        self.assertEqual(self.evaluate()[0], [100])

    def test_disjoint_video_sets(self):
        self.mask(self.gt, "one/0.png", self.frame)
        self.mask(self.pred, "two/0.png", self.frame)
        with self.assertRaisesRegex(ValueError, "No matching videos"):
            benchmark([self.gt], [self.pred], strict=False, num_processes=1, verbose=False)
        self.assertFalse((self.pred / "results.csv").exists())

    def test_quiet_mode_still_writes_results(self):
        self.pair("clip/0.png")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.evaluate()
        self.assertEqual(output.getvalue(), "")
        self.assertIn("Global score", (self.pred / "results.csv").read_text())
