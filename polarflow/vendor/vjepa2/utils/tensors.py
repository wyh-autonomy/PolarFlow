__copyright__ = (
    "Copyright (c) Meta Platforms, Inc. and affiliates.\n"
    "\n"
    "This source code is licensed under the MIT license found in the\n"
    "LICENSE file in the root directory of this source tree.\n"
    "Adapted for the V-JEPA 2.1 ViT-B video path.\n"
)

import torch


def positions(ids, height, width):
    return (
        1.0 * (ids // (height * width)),
        (ids // width % height).float() * 15 / max(1, height - 1),
        (ids % width).float() * 15 / max(1, width - 1),
    )


def rotate(x, positions):
    frequency = torch.arange(10, device=x.device, dtype=x.dtype) / 10.0
    frequency = 1.0 / 10000**frequency
    parts = []
    for i, pos in enumerate(positions):
        phase = torch.einsum("..., f -> ... f", pos, frequency)
        cos = phase.cos().repeat_interleave(2, dim=-1).to(x.dtype)
        sin = phase.sin().repeat_interleave(2, dim=-1).to(x.dtype)
        channels = x[..., i * 20 : (i + 1) * 20]
        a, b = channels.unflatten(-1, (10, 2)).unbind(-1)
        parts.append(channels * cos + torch.stack((-b, a), -1).flatten(-2) * sin)
    return torch.cat([*parts, x[..., 60:]], -1)
