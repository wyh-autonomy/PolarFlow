import torch
import torch.nn.functional as F
from torch import nn

from .vendor.vjepa2.models.vision_transformer import VideoTransformer


class VJEPAEncoder(nn.Module):
    feature_dim = 768

    def __init__(self):
        super().__init__()
        self.encoder = VideoTransformer()

    def forward(self, clip: torch.Tensor) -> list[torch.Tensor]:
        return [F.layer_norm(z, (self.feature_dim,)) for z in self.encoder(clip)]
