# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import platform
import sys

import torch


IS_APPLE_SILICON = sys.platform == "darwin" and platform.machine() == "arm64"


def get_inference_device(device):
    """Use the platform default unless the caller requests a device or auto."""
    if device is None:
        device = "auto" if IS_APPLE_SILICON else "cuda"
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)
