__copyright__ = (
    "Copyright (c) Facebook, Inc. and its affiliates.\n"
    "All rights reserved.\n"
    "\n"
    "This source code is licensed under the license found in the\n"
    "LICENSE file in the root directory of this source tree.\n"
    "\n"
    "Adapted for the V-JEPA 2.1 ViT-B video path.\n"
)

from torch import nn


class PatchEmbed3D(nn.Module):
    def __init__(self, tubelet_size):
        super().__init__()
        kernel = (tubelet_size, 16, 16)
        self.proj = nn.Conv3d(3, 768, kernel_size=kernel, stride=kernel)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)
