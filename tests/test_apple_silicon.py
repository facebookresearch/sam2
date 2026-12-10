# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
import pytest
import torch

from PIL import Image
from sam2.utils import device
from sam2.utils.misc import get_connected_components, load_video_frames


apple_silicon = pytest.mark.skipif(
    not device.IS_APPLE_SILICON, reason="requires an arm64 Mac"
)
mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")


@apple_silicon
@pytest.mark.parametrize("as_bytes", [False, True])
@pytest.mark.parametrize("backend", ["cpu", pytest.param("mps", marks=mps)])
@pytest.mark.parametrize("offload", [False, True])
def test_mp4_paths_and_bytes_preserve_frames_dimensions_and_device(
    tmp_path, as_bytes, backend, offload
):
    av = pytest.importorskip("av")
    path = tmp_path / "clip.mp4"
    values = [(40, 80, 120), (100, 140, 180), (180, 120, 60)]
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=5)
        stream.width, stream.height = 8, 6
        stream.pix_fmt = "yuv420p"
        for value in values:
            frame = av.VideoFrame.from_ndarray(
                np.full((6, 8, 3), value, dtype=np.uint8), format="rgb24"
            )
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    video = path.read_bytes() if as_bytes else str(path)
    frames, height, width = load_video_frames(
        video,
        image_size=8,
        offload_video_to_cpu=offload,
        img_mean=(0, 0, 0),
        img_std=(1, 1, 1),
        compute_device=backend,
    )
    assert (height, width) == (6, 8)
    assert frames.shape == (3, 3, 8, 8)
    assert frames.dtype == torch.float32
    assert frames.device.type == ("cpu" if offload else backend)
    for frame, value in zip(frames.cpu(), values):
        torch.testing.assert_close(
            frame.mean(dim=(1, 2)),
            torch.tensor(value) / 255,
            atol=5 / 255,
            rtol=0,
        )


@pytest.mark.parametrize(
    "apple, cuda, mps_available, expected",
    [
        (True, False, True, "mps"),
        (True, False, False, "cpu"),
        (False, False, True, "cuda"),
    ],
)
def test_builder_device_default_and_explicit_override(
    monkeypatch, apple, cuda, mps_available, expected
):
    monkeypatch.setattr(device, "IS_APPLE_SILICON", apple)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps_available)
    assert device.get_inference_device(None).type == expected
    assert device.get_inference_device("cpu") == torch.device("cpu")
    assert device.get_inference_device(torch.device("cuda:1")) == torch.device("cuda:1")


@apple_silicon
@pytest.mark.parametrize("backend", ["cpu", pytest.param("mps", marks=mps)])
def test_components_preserve_connectivity_areas_batch_and_device(backend):
    mask = torch.tensor(
        [
            [[[1, 0, 0, 1], [0, 1, 0, 0]]],
            [[[0, 0, 0, 0], [0, 1, 0, 0]]],
        ],
        dtype=torch.bool,
        device=backend,
    )
    labels, areas = get_connected_components(mask)
    assert labels.shape == areas.shape == mask.shape
    assert labels.dtype == areas.dtype == torch.int32
    assert labels.device == areas.device == mask.device
    assert torch.equal(labels > 0, mask)
    labels = labels.cpu()
    assert labels[0, 0, 0, 0] == labels[0, 0, 1, 1] != labels[0, 0, 0, 3]
    assert areas.cpu().tolist() == [
        [[[2, 0, 0, 1], [0, 2, 0, 0]]],
        [[[0, 0, 0, 0], [0, 1, 0, 0]]],
    ]


@pytest.mark.parametrize("backend", ["cpu", pytest.param("mps", marks=mps)])
def test_async_jpeg_matches_eager_float32(tmp_path, backend):
    for index, value in enumerate((17, 67)):
        pixels = np.full((6, 8, 3), [value, 130, 237], dtype=np.uint8)
        Image.fromarray(pixels).save(tmp_path / f"{index:05d}.jpg")
    settings = dict(
        video_path=str(tmp_path),
        image_size=8,
        offload_video_to_cpu=False,
        compute_device=torch.device(backend),
    )
    eager, eager_height, eager_width = load_video_frames(**settings)
    lazy, lazy_height, lazy_width = load_video_frames(
        **settings, async_loading_frames=True
    )
    lazy.thread.join(timeout=10)
    assert not lazy.thread.is_alive()
    assert (eager_height, eager_width) == (lazy_height, lazy_width) == (6, 8)
    assert lazy[0].dtype == eager.dtype == torch.float32
    assert lazy[0].device.type == eager.device.type == backend
    torch.testing.assert_close(torch.stack(list(lazy)), eager, rtol=1e-6, atol=1e-7)
