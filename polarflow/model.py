import hashlib
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .blocks import (
    SIDE_ROWS,
    SIDE_SLOTS,
    SIDE_TOKENS,
    SIDE_WIDTH,
    ActionExpertBlock,
    CameraGeometryEmbedding,
    FeatureFusion,
    FourierFeatures,
    MotionEncoder,
    RMSNorm,
    WorldExpertBlock,
    apply_mrope,
    mrope_factors,
    pool_side,
    world_geometry_embedding,
)
from .config import HISTORY_SCALE, VISUAL_GROUP_TIMES, PolarFlowConfig
from .controls import ControlSpace


def planning_noise(tokens, *, device="cpu"):
    if isinstance(tokens, str):
        tokens = [tokens]
    rows = []
    for token in tokens:
        value = int(hashlib.sha256(token.encode()).hexdigest()[:16], 16)
        rng = torch.Generator(device="cpu").manual_seed(value % (2**63 - 1))
        rows.append(torch.randn(40, 2, generator=rng, dtype=torch.float32, device="cpu"))
    return torch.stack(rows).to(device)


@dataclass
class SceneContext:
    kv: list
    history_embedding: torch.Tensor
    ego_command_embedding: torch.Tensor
    scene_condition: torch.Tensor


class PolarFlow(nn.Module):
    def __init__(self, config: PolarFlowConfig):
        super().__init__()
        self.config = config
        if config.backbone == "dino":
            from .dino import DINOv3VideoEncoder

            self.visual_encoder = DINOv3VideoEncoder()
        else:
            from .vjepa import VJEPAEncoder

            self.visual_encoder = VJEPAEncoder()
        d = config.width
        self.feature_fusion = FeatureFusion()
        self.ego_encoder = MotionEncoder(1, d)
        self.time_fourier = FourierFeatures(0.5, 1.75)
        self.space_fourier = FourierFeatures(0.125, 2.5)
        self.world_position = nn.Linear(60, d, bias=False)
        self.source_embedding = nn.Embedding(9, d)
        self.scene_registers = nn.Parameter(torch.zeros(config.num_registers, d))
        self.future_query = nn.Parameter(torch.zeros(d))
        self.register_start = 2 * config.patches_per_group + SIDE_TOKENS + 4
        self.future_start = self.register_start + config.num_registers
        self.world_expert = nn.ModuleList([WorldExpertBlock(config) for _ in range(config.world_depth)])
        self.camera_geometry_embedding = CameraGeometryEmbedding(d)
        self.register_buffer("history_scale", torch.tensor(HISTORY_SCALE), persistent=False)
        self._build_action(d)
        self._init_positions(config)

    def _build_action(self, d):
        self.controls = ControlSpace()
        self.fourier = FourierFeatures()
        self.history_encoder = MotionEncoder(4, d)
        self.ego_command_encoder = MotionEncoder(1, d)
        self.action_expert = nn.ModuleList([ActionExpertBlock(self.config) for _ in range(8)])
        self.action_input = nn.Sequential(
            nn.Linear(40, 512),
            nn.SiLU(),
            RMSNorm(512, eps=1e-5),
            nn.Linear(512, 512),
            nn.SiLU(),
            RMSNorm(512, eps=1e-5),
            nn.Linear(512, d),
            nn.LayerNorm(d),
        )
        self.action_position = nn.Linear(20, d, bias=False)
        self.action_fusion = nn.Linear(3 * d, d)
        self.input_norm = nn.LayerNorm(d)
        self.condition_registers = nn.Linear(d, d, bias=False)
        self.condition_history = nn.Linear(d, d, bias=False)
        self.condition_ego_command = nn.Linear(d, d, bias=False)
        self.condition_norm = nn.LayerNorm(d)
        self.flow_embedding = nn.Sequential(nn.Linear(20, d), nn.SiLU(), nn.Linear(d, d))
        self.flow_condition_bias = nn.Parameter(torch.zeros(d))
        self.output_norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.output_modulation = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        self.velocity_head = nn.Linear(d, 2)

    def _init_positions(self, config):
        d = config.width
        self.register_buffer("action_times", torch.arange(1, 41, dtype=torch.float32) * 0.1, persistent=False)
        positions, sources = self._world_layout()
        self.register_buffer("world_coordinates", positions, persistent=False)
        self.register_buffer("world_sources", sources, persistent=False)
        self.register_buffer("world_has_time", sources != 2, persistent=False)
        self.register_buffer(
            "world_has_space", (sources == 0) | (sources == 3) | (sources >= 5), persistent=False
        )
        head_dim = d // config.heads
        world_rope = positions[:, [0, 2, 1]].clone()
        world_rope[:, 1:] *= (config.image_size[1] // 16) / 2
        action_rope = torch.stack(
            [self.action_times, torch.zeros_like(self.action_times), torch.zeros_like(self.action_times)], -1
        )
        for name, coordinates, spatial in (
            ("world", world_rope, self.world_has_space),
            ("world_read", world_rope, torch.zeros_like(self.world_has_space)),
            ("action", action_rope, torch.zeros(40, dtype=torch.bool)),
        ):
            timed = self.world_has_time if name.startswith("world") else None
            cos, sin = mrope_factors(coordinates, head_dim, has_time=timed, has_space=spatial)
            self.register_buffer(f"{name}_rotary_cos", cos, persistent=False)
            self.register_buffer(f"{name}_rotary_sin", sin, persistent=False)

    def _world_layout(self):
        cfg = self.config
        h, w = cfg.image_size[0] // 16, cfg.image_size[1] // 16
        y, x = torch.meshgrid(
            2 * (torch.arange(h).float() + 0.5) / w - h / w,
            2 * (torch.arange(w).float() + 0.5) / w - 1,
            indexing="ij",
        )
        xy = torch.stack([x.flatten(), y.flatten()], -1)
        past, future = torch.tensor(VISUAL_GROUP_TIMES).split((2, 4))
        past_coords = torch.cat([past.repeat_interleave(h * w)[:, None], xy.repeat(2, 1)], -1)
        ego_coords = torch.stack([torch.arange(-3, 1) * 0.5, torch.zeros(4), torch.zeros(4)], -1)
        future_coords = torch.cat([future.repeat_interleave(h * w)[:, None], xy.repeat(4, 1)], -1)
        num_registers = len(self.scene_registers)
        rows, columns = (SIDE_ROWS[1] - SIDE_ROWS[0]) // 16, SIDE_WIDTH // 16
        side_y = 2 * (torch.arange(rows).float() + SIDE_ROWS[0] // 16 + 0.5) / w - h / w
        azimuth = 69.9 - 2.254 * torch.arange(columns).float()
        left_x, right_x = -azimuth / 36.1, azimuth.flip(0) / 36.1
        side_xy = torch.cat(
            [
                torch.stack(torch.meshgrid(side_y, x, indexing="ij")[::-1], -1).flatten(0, 1)
                for x in (left_x, right_x)
            ]
        )
        side_coords = torch.cat(
            [
                torch.cat(
                    [
                        past[-cfg.side_history_groups :].repeat_interleave(rows * columns)[:, None],
                        xy.repeat(cfg.side_history_groups, 1),
                    ],
                    -1,
                )
                for xy in side_xy.reshape(2, rows * columns, 2)
            ]
        )
        side_sources = torch.cat(
            [torch.full((cfg.side_history_groups * rows * columns,), source) for source in (5, 6)]
        )
        side_future_xy = pool_side(side_xy.view(2, rows * columns, 2)).flatten(0, 1)
        cells = len(side_future_xy) // 2
        side_future_sources = torch.cat([torch.full((cells,), 7), torch.full((cells,), 8)])
        future_coords = torch.cat(
            [
                torch.cat(
                    [
                        future_coords[group * h * w : (group + 1) * h * w],
                        torch.cat(
                            [torch.full((len(side_future_xy), 1), float(future[group])), side_future_xy], -1
                        ),
                    ]
                )
                for group in range(4)
            ]
        )
        future_sources = torch.cat([torch.full((h * w,), 3), side_future_sources]).repeat(4)
        coords = torch.cat(
            [past_coords, side_coords, ego_coords, torch.zeros(num_registers, 3), future_coords]
        )
        sources = torch.cat(
            [
                torch.zeros(2 * h * w),
                side_sources,
                torch.ones(4),
                torch.full((num_registers,), 2),
                future_sources,
            ]
        ).long()
        return coords, sources

    def _world_positions(self):
        time = self.time_fourier(self.world_coordinates[:, 0] / 4.0)
        time = time * self.world_has_time[:, None]
        space = self.space_fourier(self.world_coordinates[:, 1:]).flatten(-2) * self.world_has_space[:, None]
        return self.world_position(torch.cat([time, space], -1)) + self.source_embedding(self.world_sources)

    def run_world_expert(self, features, front, sides):
        cfg = self.config
        history = features["history"].float()
        ego = self.ego_encoder((history / self.history_scale)[:, :, None])
        b = len(history)
        observations = torch.cat([front, sides, ego, self.scene_registers.expand(b, -1, -1)], 1)
        future = self.future_query.expand(b, 4 * (cfg.patches_per_group + SIDE_SLOTS), -1)
        hidden = torch.cat([observations, future], 1) + self._world_positions()[None]
        hidden = hidden + world_geometry_embedding(self, features).to(hidden.dtype)
        kv = []
        rotary = (self.world_rotary_cos, self.world_rotary_sin)
        for i, block in enumerate(self.world_expert):
            hidden, (key, value) = block(hidden, rotary)
            n = self.future_start if i < 2 else key.shape[-2]
            rotation = (self.world_read_rotary_cos[:n], self.world_read_rotary_sin[:n])
            key = apply_mrope(key[:, :, :n], rotation)
            kv.append((key, value[:, :, :n]))
        return hidden, kv

    def encode_scene(self, features):
        cfg = self.config
        history = features["history"].float()
        images, sides = features["images"], features["side_images"]
        if images.shape[1:] != (3, 4, *cfg.image_size) or sides.shape[1:] != (2, 3, 4, 160, 368):
            raise ValueError("Expected four historical frames per camera")
        front = self.feature_fusion(self.visual_encoder(images))
        side = self.feature_fusion(self.visual_encoder(sides.flatten(0, 1).to(images.dtype))).reshape(
            len(images), SIDE_TOKENS, -1
        )
        hidden, kv = self.run_world_expert(features, front, side)
        registers = hidden[:, self.register_start : self.future_start]
        ego = features["ego"].float() / self.history_scale[:4]
        command = features["navigation"].float()
        history_embedding = self.history_encoder(history / self.history_scale)
        ego_command_embedding = self.ego_command_encoder(torch.cat([ego, command], -1)[:, None])
        summary = F.layer_norm(registers, (cfg.width,)).mean(1)
        scene_condition = self.condition_norm(
            self.condition_registers(F.layer_norm(summary, (cfg.width,)))
            + self.condition_history(history_embedding)
            + self.condition_ego_command(ego_command_embedding)
        )
        return SceneContext(kv, history_embedding, ego_command_embedding, scene_condition)

    def _flow_velocity(self, noisy, context):
        n = noisy.shape[1]
        tau_features = self.fourier(noisy.new_zeros(len(noisy)))
        encoded = torch.cat([self.fourier(noisy[..., 0]), self.fourier(noisy[..., 1])], -1)
        action = self.action_input(encoded.to(self.action_input[0].weight.dtype))
        action = action + self.action_position(self.time_fourier(self.action_times / 4.0))[None]
        hidden = self.input_norm(
            self.action_fusion(
                torch.cat(
                    [
                        action,
                        context.history_embedding[:, None].expand(-1, n, -1),
                        context.ego_command_embedding[:, None].expand(-1, n, -1),
                    ],
                    -1,
                )
            )
        )
        flow = self.flow_embedding(tau_features)
        condition = context.scene_condition + flow + self.flow_condition_bias
        rotary = (self.action_rotary_cos, self.action_rotary_sin)
        for block, kv in zip(self.action_expert, context.kv):
            count = kv[0].shape[-2]
            bias = block.attention_bias(
                self.action_times,
                self.world_coordinates[:count, 0],
                self.world_has_time[:count],
                self.world_sources[:count],
            )
            hidden = block(hidden, condition, kv, bias, rotary)
        shift, scale = self.output_modulation(condition).chunk(2, -1)
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            modulated = (
                self.output_norm(hidden.float()) * (1 + scale.float()[:, None]) + shift.float()[:, None]
            )
            return self.velocity_head(modulated)

    @torch.inference_mode()
    def plan(self, features, noise=None):
        speed = features["v0"].float()
        batch = len(features["images"])
        if speed.shape != (batch,):
            raise ValueError("Expected one initial speed per scene")
        if noise is None:
            noise = torch.randn(batch, 40, 2, device=speed.device)
        if noise.shape != (batch, 40, 2):
            raise ValueError("Expected Gaussian noise of shape [B,40,2]")
        noise = noise.to(device=speed.device, dtype=torch.float32)
        context = self.encode_scene(features)
        normalized = noise + self._flow_velocity(noise, context)
        raw = normalized * self.controls.std + self.controls.mean
        controls, speeds = self.controls.project_physical(raw, speed)
        dense = self.controls.integrate(controls, speeds)
        return {
            "raw_controls": raw,
            "controls": controls,
            "dense_trajectory": dense,
            "trajectory": dense[:, 4::5],
        }

    def forward(self, features, *, noise=None):
        return self.plan(features, noise)
