__copyright__ = (
    "Copyright (c) Facebook, Inc. and its affiliates.\n"
    "All rights reserved.\n"
    "\n"
    "This source code is licensed under the license found in the\n"
    "LICENSE file in the root directory of this source tree.\n"
    "Adapted for the V-JEPA 2.1 ViT-B video path.\n"
)

import torch.nn.functional as F
from torch import nn

from ...utils.tensors import rotate


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(768, 2304)
        self.proj = nn.Linear(768, 768)

    def forward(self, x, positions):
        q, k, v = self.qkv(x).unflatten(-1, (3, 12, 64)).permute(2, 0, 3, 1, 4).unbind(0)
        attn = F.scaled_dot_product_attention(rotate(q, positions), rotate(k, positions), v)
        return self.proj(attn.transpose(1, 2).reshape_as(x))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(768, 3072)
        self.fc2 = nn.Linear(3072, 768)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(768, eps=1e-6)
        self.attn = Attention()
        self.norm2 = nn.LayerNorm(768, eps=1e-6)
        self.mlp = MLP()

    def forward(self, x, positions):
        x = x + self.attn(self.norm1(x), positions)
        return x + self.mlp(self.norm2(x))
