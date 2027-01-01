from dataclasses import dataclass

BACKBONE_NAMES = {"vjepa": "V-JEPA 2.1 ViT-B", "dino": "DINOv3 ViT-B/16"}
STAGE_NAMES = {"sft": "PolarFlow (SFT)", "rl": "PolarFlow (RL)"}

VISUAL_GROUP_TIMES = (-1.25, -0.25, 0.75, 1.75, 2.75, 3.75)
HISTORY_SCALE = (10.0, 10.0, 5.0, 5.0, 1.0, 1.0, 1.0, 1.0)


@dataclass(frozen=True)
class PolarFlowConfig:
    backbone: str

    image_size = (256, 512)
    patches_per_group = 512
    side_history_groups = 2
    width = 768
    heads = 12
    ffn_width = 2048
    world_depth = 8
    num_registers = 16
