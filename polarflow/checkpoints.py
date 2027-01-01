import hashlib
from pathlib import Path

import torch

from .config import BACKBONE_NAMES, STAGE_NAMES, PolarFlowConfig
from .model import PolarFlow


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(8 * 1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def load_planner(path, *, device="cpu", stage=None, backbone=None):
    source = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(source, dict) or set(source) != {"format", "stage", "backbone", "model"}:
        raise ValueError("Expected a standalone PolarFlow planner")
    if source["format"] != "polarflow-planner-v1" or not isinstance(source["model"], dict):
        raise ValueError("Unsupported PolarFlow planner format")
    if source["stage"] not in STAGE_NAMES or source["backbone"] not in BACKBONE_NAMES:
        raise ValueError("Invalid planner stage or backbone")
    for key, expected in (("stage", stage), ("backbone", backbone)):
        if expected is not None and source[key] != expected:
            raise ValueError(f"Expected {key}={expected}, found {source[key]}")
    with torch.random.fork_rng(devices=[]):
        model = PolarFlow(PolarFlowConfig(source["backbone"]))
    state = source["model"]
    for key, value in model.controls.state_dict().items():
        actual = state.get(f"controls.{key}")
        if not isinstance(actual, torch.Tensor) or not torch.equal(actual, value):
            raise ValueError(f"Incompatible control normalization: {key}")
    model.load_state_dict(state, strict=True)
    model.weight_stage = source["stage"]
    return model.eval().requires_grad_(False).to(device)
