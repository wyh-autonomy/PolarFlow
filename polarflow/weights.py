import argparse
from pathlib import Path

from .checkpoints import load_planner
from .config import BACKBONE_NAMES, STAGE_NAMES


def main():
    parser = argparse.ArgumentParser(
        prog="python -m polarflow.weights",
        description="Verify a standalone PolarFlow planner.",
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--backbone", choices=tuple(BACKBONE_NAMES))
    parser.add_argument("--stage", choices=("sft", "rl"))
    args = parser.parse_args()
    model = load_planner(args.checkpoint, backbone=args.backbone, stage=args.stage)
    print(STAGE_NAMES[model.weight_stage], BACKBONE_NAMES[model.config.backbone])


if __name__ == "__main__":
    main()
