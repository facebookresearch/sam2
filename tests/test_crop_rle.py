import unittest
from itertools import combinations, product

import torch

from sam2.utils.amg import crop_masks_to_rle, mask_to_rle_pytorch, uncrop_masks


class TestCropRLE(unittest.TestCase):
    def test_all_three_by_three_crops(self):
        # Include all-zero, all-one, single-pixel and full-height crops.
        for x0, x1 in combinations(range(4), 2):
            for y0, y1 in combinations(range(4), 2):
                box = [x0, y0, x1, y1]
                height, width = y1 - y0, x1 - x0
                bits = list(product([False, True], repeat=height * width))
                masks = torch.tensor(bits).reshape(-1, height, width)
                with self.subTest(box=box):
                    padded = uncrop_masks(masks, box, 3, 3)
                    self.assertEqual(
                        crop_masks_to_rle(masks, box, 3, 3),
                        mask_to_rle_pytorch(padded),
                    )
                    self.assertEqual(crop_masks_to_rle(masks[:0], box, 3, 3), [])
