import torch
from torch import nn


class ControlSpace(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor([-0.027049075290579493, 0.021218542478484353]))
        self.register_buffer("std", torch.tensor([0.8536942679565535, 0.1266649503414964]))

    def velocity(self, physical, v0):
        initial = (v0 * 0.975).to(device=physical.device, dtype=physical.dtype)
        velocity = torch.cat(
            [initial[..., None], initial[..., None] + (physical[..., 0] * 0.1).cumsum(-1)], -1
        )
        velocity = torch.where((initial >= 0)[..., None], velocity.clamp_min(0), velocity)
        return velocity

    def project_physical(self, physical, v0):
        physical = physical.float() if physical.dtype in (torch.float16, torch.bfloat16) else physical
        velocity = self.velocity(physical, v0)
        mean_speed = (velocity[..., :-1] + velocity[..., 1:]) * 0.5
        lower, upper = (-0.33, 0.33)
        limits = torch.stack([lower * mean_speed, upper * mean_speed], -1)
        omega = physical[..., 1].clamp(limits.min(-1).values, limits.max(-1).values)
        return torch.stack([physical[..., 0], omega], -1), velocity

    @staticmethod
    def integrate(safe, velocity):
        yaw = torch.cat([torch.zeros_like(velocity[..., :1]), (safe[..., 1] * 0.1).cumsum(-1)], -1)
        xy = torch.stack(
            [
                (
                    (velocity[..., :-1] * yaw[..., :-1].cos() + velocity[..., 1:] * yaw[..., 1:].cos()) * 0.05
                ).cumsum(-1),
                (
                    (velocity[..., :-1] * yaw[..., :-1].sin() + velocity[..., 1:] * yaw[..., 1:].sin()) * 0.05
                ).cumsum(-1),
            ],
            -1,
        )
        heading = yaw[..., 1:]
        heading = torch.atan2(heading.sin(), heading.cos())
        return torch.cat([xy, heading[..., None]], -1)
