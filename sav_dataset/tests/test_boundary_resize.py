import tempfile
import unittest
from pathlib import Path
import numpy as np
from sav_dataset.utils.sav_benchmark import _seg2bmap


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.gt = self.root / "gt"
        self.pred = self.root / "pred"
        self.frame = np.eye(8, dtype=np.uint8)

    def test_boundary_downsampling(self):
        boundary = _seg2bmap(self.frame)
        expected = np.zeros((4, 4), dtype=bool)
        y, x = np.nonzero(boundary)
        expected[y // 2, x // 2] = True
        np.testing.assert_array_equal(_seg2bmap(self.frame, 4, 4), expected)
        with self.assertRaises(ValueError):
            _seg2bmap(self.frame, 4, 6)
