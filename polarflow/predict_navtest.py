import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from . import load_planner, planning_noise
from .navtest import check_cache, scene_filter
from .navtest_inputs import NavtestInputs


def predict(model, dataset, device, workers):
    batches = DataLoader(dataset, batch_size=1, num_workers=workers, pin_memory=device.type == "cuda")
    tokens, poses = [], []
    for keys, features in tqdm(batches, desc="navtest"):
        observed = {name: t.to(device, non_blocking=True) for name, t in features.items()}
        result = model.plan(observed, noise=planning_noise(keys, device=device))
        tokens.append(keys[0])
        poses.append(result["trajectory"][0].cpu().numpy())
    trajectories = np.stack(poses)
    if not np.isfinite(trajectories).all():
        raise ValueError("Non-finite trajectory")
    return tokens, trajectories


def save_predictions(path, tokens, poses, split_tokens):
    if len(tokens) != len(split_tokens) or set(tokens) != set(split_tokens):
        raise ValueError("Expected one prediction per navtest scene")
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as stream:
        np.savez(stream, navtest_poses=poses[np.argsort(tokens)])


def main():
    parser = argparse.ArgumentParser(
        description="Generate one four-second trajectory per navtest scene from a PolarFlow planner.",
    )
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--stage", choices=("sft", "rl"), required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--metric-cache-path", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda", type=torch.device)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 0 or args.output.exists():
        parser.error("Use nonnegative workers and a new prediction file")
    split = scene_filter()
    if args.metric_cache_path is not None:
        check_cache("v1", args.metric_cache_path, split.tokens)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = load_planner(args.checkpoint, stage=args.stage, device=args.device)
    dataset = NavtestInputs(args.data_root, split)
    tokens, poses = predict(model, dataset, args.device, args.workers)
    save_predictions(args.output, tokens, poses, split.tokens)


if __name__ == "__main__":
    main()
