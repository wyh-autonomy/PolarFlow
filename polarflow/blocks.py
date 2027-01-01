import math

import torch
import torch.nn.functional as F
from torch import nn

SIDE_ROWS = (96, 256)
SIDE_WIDTH = 368
SIDE_TOKENS = 920
SIDE_SLOTS = 120


class FourierFeatures(nn.Module):
    def __init__(self, minimum=1.0, maximum=100.0):
        super().__init__()
        self.register_buffer(
            "frequencies", torch.logspace(math.log10(minimum), math.log10(maximum), 10), persistent=False
        )

    def forward(self, x):
        phase = x.float()[..., None] * self.frequencies * (2 * torch.pi)
        return torch.cat([phase.sin(), phase.cos()], -1) * (2**0.5)


class RMSNorm(nn.Module):
    def __init__(self, width, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return normalized.to(x.dtype) * self.weight


def unit_norm(x):
    return F.normalize(x.float(), dim=-1).to(x.dtype)


def mrope_factors(coordinates, head_dim, has_time=None, has_space=None):
    pairs = head_dim // 6
    if head_dim % 2 or pairs < 1:
        raise ValueError("mRoPE needs an even head dimension of at least six")
    frequency = 10000.0 ** (-torch.arange(pairs, device=coordinates.device).float() / pairs)
    phase = coordinates.float()[..., None] * frequency
    if has_time is not None:
        phase[:, 0] *= has_time[:, None]
    if has_space is not None:
        phase[:, 1:] *= has_space[:, None, None]
    phase = F.pad(phase.flatten(-2), (0, head_dim // 2 - 3 * pairs))
    return phase.cos(), phase.sin()


def apply_mrope(x, factors):
    pairs = x.shape[-1] // 6
    axis_dim = 2 * pairs
    axes = x.float()[..., : 3 * axis_dim].unflatten(-1, (3, axis_dim))
    first, second = axes.chunk(2, -1)
    cos, sin = (factor[:, : 3 * pairs].float().view(-1, 3, pairs)[None, None] for factor in factors)
    rotated = torch.cat([first * cos - second * sin, second * cos + first * sin], -1).flatten(-2)
    return torch.cat([rotated, x.float()[..., 3 * axis_dim :]], -1).to(x.dtype)


class QueryScale(nn.Module):
    max_log_scale = math.log(100.0)

    def __init__(self, config):
        super().__init__()
        self.log_scale = nn.Parameter(torch.zeros(config.heads))

    def forward(self, q):
        scale = self.log_scale.clamp(max=self.max_log_scale).exp()
        return unit_norm(q) * scale[:, None, None].to(q.dtype)


class SwiGLU(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.in_proj = nn.Linear(width, 2 * hidden, bias=False)
        self.out_proj = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        gate, value = self.in_proj(x).chunk(2, -1)
        return self.out_proj(F.silu(gate) * value)


class FeatureFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_norm = nn.LayerNorm(4 * 768)
        self.proj = nn.Linear(4 * 768, 768)

    def forward(self, layers):
        if len(layers) != 4 or any(z.shape != layers[0].shape or z.shape[-1] != 768 for z in layers):
            raise ValueError("Feature fusion requires four aligned 768-dimensional dense feature maps")
        return self.proj(self.input_norm(torch.cat(layers, dim=-1)))


class MotionEncoder(nn.Module):
    def __init__(
        self,
        rows,
        width,
    ):
        super().__init__()
        self.fourier = FourierFeatures()
        self.motion = nn.Sequential(nn.Linear(rows * 80, width), nn.SiLU(), nn.Linear(width, width))
        self.command = nn.Linear(rows * 4, width, bias=False)
        self.norm = nn.LayerNorm(width)

    def forward(self, states):
        motion = self.fourier(states[..., :4]).flatten(-3)
        command = states[..., 4:].flatten(-2)
        weight = self.motion[0].weight
        embedded = self.motion(motion.to(weight.dtype)) + self.command(command.to(weight.dtype))
        return self.norm(embedded)


SIDE_GRID = ((SIDE_ROWS[1] - SIDE_ROWS[0]) // 16, SIDE_WIDTH // 16)


def pool_side(tokens):
    n, _, c = tokens.shape
    grid = tokens.transpose(1, 2).reshape(n, c, *SIDE_GRID)
    return F.avg_pool2d(grid, 2, ceil_mode=True, count_include_pad=False).flatten(2).transpose(1, 2)


class WorldExpertBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.heads
        observed = 2 * config.patches_per_group + SIDE_TOKENS + 4 + config.num_registers
        self.group_ends = [observed + group * (config.patches_per_group + SIDE_SLOTS) for group in range(5)]
        self.norm_attn, self.norm_ffn = RMSNorm(config.width), RMSNorm(config.width)
        self.qkv = nn.Linear(config.width, 3 * config.width, bias=False)
        self.query_scale = QueryScale(config)
        self.out = nn.Linear(config.width, config.width, bias=False)
        self.ffn = SwiGLU(config.width, config.ffn_width)

    def forward(self, hidden, rotary):
        b, n, d = hidden.shape
        q, k, v = (
            self.qkv(self.norm_attn(hidden))
            .view(b, n, 3, self.heads, d // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        k_base = unit_norm(k)
        q, k = apply_mrope(self.query_scale(q), rotary), apply_mrope(k_base, rotary)
        starts = [0] + self.group_ends[:-1]
        attention = torch.cat(
            [
                F.scaled_dot_product_attention(q[:, :, start:end], k[:, :, :end], v[:, :, :end], scale=1.0)
                for start, end in zip(starts, self.group_ends)
            ],
            dim=2,
        )
        hidden = hidden + self.out(attention.transpose(1, 2).reshape(b, n, d))
        return hidden + self.ffn(self.norm_ffn(hidden)), (k_base, v)


class ActionExpertBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.width
        self.heads = config.heads
        self.norm_attn = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.norm_ffn = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.query_scale = QueryScale(config)
        self.out = nn.Linear(d, d, bias=False)
        self.ffn = SwiGLU(d, config.ffn_width)
        self.time_slope = nn.Parameter(torch.zeros(config.heads))
        self.source_bias = nn.Parameter(torch.zeros(config.heads, 9))

    @staticmethod
    def modulate(x, norm, shift, scale):
        return norm(x) * (1 + scale[:, None]) + shift[:, None]

    def attention_bias(self, action_times, world_times, world_has_time, world_sources):
        times = torch.cat([world_times, action_times])
        has_time = torch.cat([world_has_time, torch.ones_like(action_times, dtype=torch.bool)])
        delta = (action_times[:, None] - times[None]).abs()
        sources = torch.cat([world_sources, torch.full_like(action_times, 4, dtype=torch.long)])
        temporal = -F.softplus(self.time_slope)[:, None, None] * delta * has_time
        return temporal + self.source_bias[:, sources][:, None]

    def forward(self, hidden, condition, kv, bias, rotary):
        b, n, d = hidden.shape
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = self.modulation(condition).chunk(6, -1)
        action = self.modulate(hidden, self.norm_attn, shift_a, scale_a)
        q, k, v = self.qkv(action).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = apply_mrope(self.query_scale(q), rotary), apply_mrope(unit_norm(k), rotary)
        cached_k, cached_v = kv
        keys, values = torch.cat([cached_k, k], -2), torch.cat([cached_v, v], -2)
        attention = F.scaled_dot_product_attention(q, keys, values, attn_mask=bias.to(q.dtype), scale=1.0)
        hidden = hidden + gate_a[:, None] * self.out(attention.transpose(1, 2).reshape(b, n, d))
        ffn_input = self.modulate(hidden, self.norm_ffn, shift_f, scale_f)
        return hidden + gate_f[:, None] * self.ffn(ffn_input)


class CameraGeometryEmbedding(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("frequencies", torch.tensor([1.0, 2.0, 4.0, 8.0]), persistent=False)
        self.projection = nn.Sequential(nn.Linear(54, width), nn.SiLU(), nn.Linear(width, width, bias=False))

    def forward(self, geometry):
        geometry = geometry.float()
        values = torch.cat([geometry[..., :3] / 20.0, geometry[..., 3:]], -1)
        phase = values[..., None] * self.frequencies * torch.pi
        encoded = torch.cat([values, phase.sin().flatten(-2), phase.cos().flatten(-2)], -1)
        return self.projection(encoded.to(self.projection[0].weight.dtype))


def world_geometry_embedding(model, features):
    front, side = features["camera_geometry_front"], features["camera_geometry_side"]
    b, p = features["images"].shape[0], model.config.patches_per_group
    if front.shape != (b, 2, p, 6) or side.shape != (b, 2, 2, 230, 6):
        raise ValueError("Expected historical camera geometry Bx2xPx6 and Bx2x2x230x6")
    if not torch.isfinite(front).all() or not torch.isfinite(side).all():
        raise ValueError("Camera geometry must be finite")
    latest_side = side[:, :, -1]
    coarse = pool_side(latest_side.reshape(b * 2, 230, 6)).reshape(b, 120, 6)
    coarse = torch.cat([coarse[..., :3], F.normalize(coarse[..., 3:], dim=-1)], -1)
    future = torch.cat([front[:, -1], coarse], 1).repeat(1, 4, 1)
    zeros = front.new_zeros(b, 4 + model.config.num_registers, 6)
    geometry = torch.cat([front.flatten(1, 2), side.flatten(1, 3), zeros, future], 1)
    embedded = model.camera_geometry_embedding(geometry)
    return embedded * model.world_has_space[None, :, None]
