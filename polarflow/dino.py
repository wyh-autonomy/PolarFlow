import torch
import torch.nn.functional as F
from torch import nn
from transformers import DINOv3ViTConfig, DINOv3ViTModel

from .config import VISUAL_GROUP_TIMES


class DINOv3VideoEncoder(nn.Module):
    feature_dim = 768
    output_layers = (5, 7, 9, 11)

    def __init__(self):
        super().__init__()
        image_config = DINOv3ViTConfig(
            hidden_size=768,
            intermediate_size=3072,
            num_hidden_layers=12,
            num_attention_heads=12,
            patch_size=16,
            num_register_tokens=4,
            attn_implementation="sdpa",
        )
        self.encoder = DINOv3ViTModel(image_config)
        self.difference = nn.Conv2d(3, self.feature_dim, kernel_size=16, stride=16, bias=False)
        head_dim = image_config.hidden_size // image_config.num_attention_heads
        frequencies = 10000.0 ** (-torch.arange(0, head_dim, 2).float() / head_dim)
        self.register_buffer("time_frequency", frequencies, persistent=False)
        self.register_buffer("group_times", torch.tensor(VISUAL_GROUP_TIMES), persistent=False)

    def _positions(self, images, groups, prefix_count):
        spatial_cos, spatial_sin = self.encoder.rope_embeddings(images)
        times = self.group_times[1:2] if groups == 1 else self.group_times[:groups]
        phase = ((times - times[0])[:, None] * self.time_frequency).repeat(1, 2)
        time_cos, time_sin = phase.cos(), phase.sin()
        patch_cos = time_cos[:, None] * spatial_cos - time_sin[:, None] * spatial_sin
        patch_sin = time_sin[:, None] * spatial_cos + time_cos[:, None] * spatial_sin
        return (
            torch.cat((time_cos.repeat_interleave(prefix_count, 0), patch_cos.flatten(0, 1))),
            torch.cat((time_sin.repeat_interleave(prefix_count, 0), patch_sin.flatten(0, 1))),
        )

    def forward(self, clip):
        batch, _, frames, height, width = clip.shape
        if height % 16 or width % 16:
            raise ValueError("DINO video dimensions must be multiples of the 16-pixel patch size")
        groups = frames // 2
        embed = self.encoder.embeddings
        clip = clip.to(dtype=embed.patch_embeddings.weight.dtype)
        early = clip[:, :, ::2].transpose(1, 2).reshape(-1, 3, height, width)
        late = clip[:, :, 1::2].transpose(1, 2).reshape_as(early)
        patches = embed.patch_embeddings(late) + self.difference(early - late)
        patches = patches.flatten(2).transpose(1, 2).reshape(batch, -1, self.feature_dim)
        prefix = torch.cat((embed.cls_token, embed.register_tokens), dim=1)
        cos, sin = self._positions(late, groups, prefix.shape[1])
        prefix = prefix.repeat(1, groups, 1).expand(batch, -1, -1)
        prefix_length = prefix.shape[1]
        hidden = torch.cat((prefix, patches), dim=1)
        outputs = []
        for index, block in enumerate(self.encoder.layer):
            hidden = block(hidden, position_embeddings=(cos, sin), attention_mask=None)
            if index in self.output_layers:
                outputs.append(F.layer_norm(hidden[:, prefix_length:], (self.feature_dim,)))
        return outputs
