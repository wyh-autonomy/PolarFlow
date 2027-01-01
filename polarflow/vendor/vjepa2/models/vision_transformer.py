__copyright__ = (
    "Copyright (c) Facebook, Inc. and its affiliates.\n"
    "All rights reserved.\n"
    "\n"
    "This source code is licensed under the license found in the\n"
    "LICENSE file in the root directory of this source tree.\n"
    "Adapted for the V-JEPA 2.1 ViT-B video inference path.\n"
)

import torch
from torch import nn

from ..utils.tensors import positions
from .utils.modules import Block
from .utils.patch_embed import PatchEmbed3D


class VideoTransformer(nn.Module):
    out_layers = (5, 7, 9, 11)
    hierarchical_layers = (2, 5, 8, 11)

    def __init__(self):
        super().__init__()
        self.patch_embed = PatchEmbed3D(2)
        self.video_mod_embed = nn.Parameter(torch.zeros(1, 1, 768))
        self.blocks = nn.ModuleList(Block() for _ in range(12))
        self.patch_embed_img = PatchEmbed3D(1)
        self.img_mod_embed = nn.Parameter(torch.zeros(1, 1, 768))
        self.norms_block = nn.ModuleList(nn.LayerNorm(768, eps=1e-6) for _ in self.hierarchical_layers)

    def forward(self, clip):
        x = self.patch_embed(clip)
        x = x + self.video_mod_embed.to(x.dtype)
        ids = torch.arange(x.shape[1], device=x.device)
        pos = positions(ids, clip.size(-2) // 16, clip.size(-1) // 16)
        outputs = []
        for i, block in enumerate(self.blocks):
            x = block(x, pos)
            if i in self.out_layers:
                if i in self.hierarchical_layers:
                    outputs.append(self.norms_block[self.hierarchical_layers.index(i)](x))
                else:
                    outputs.append(x)
        return outputs
