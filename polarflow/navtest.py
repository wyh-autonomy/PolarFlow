import argparse
import hashlib
import json
import lzma
import pickle
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .checkpoints import digest
from .metric_cache import metric_paths

SCENES = 12146
TOKEN_SHA256 = "8d42fef68542f095d0e03894fdaf38babfdc89f3fd7cdc26080c3a6009cb4108"
SCORERS = {
    "v1": (
        "default_scoring_parameters.yaml",
        "66563a99d9d52875cdb93d67e888d32303a9c41560bb785a565bafd9482df428",
    ),
    "v2": ("scorer/pdm_scorer.yaml", "7047ff088ad32bb9c747bdff3248e54c21f29c5ec9b19015f0a602557fe60d1d"),
}


def config_dir():
    import navsim

    return Path(navsim.__file__).resolve().parent / "planning/script/config"


def scene_filter():
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    path = config_dir() / "common/train_test_split/scene_filter/navtest.yaml"
    split = instantiate(OmegaConf.load(path))
    tokens = split.tokens or []
    checksum = hashlib.sha256("\n".join(sorted(tokens)).encode()).hexdigest()
    if len(tokens) != SCENES or checksum != TOKEN_SHA256 or split.num_history_frames != 4:
        raise ValueError("Expected the complete NAVSIM navtest split with four history frames")
    return split


def check_cache(protocol, root, tokens):
    name, expected = SCORERS[protocol]
    path = config_dir() / "pdm_scoring" / name
    if not path.is_file() or digest(path) != expected:
        raise ValueError(f"Wrong NAVSIM devkit or scoring configuration for {protocol}")
    paths = metric_paths(root, tokens, exact=True)
    sample = load_cache(next(iter(paths.values())))
    if hasattr(sample, "scene_type") != (protocol == "v2"):
        raise ValueError(f"Metric cache is incompatible with {protocol}")
    return paths


@lru_cache(maxsize=1)
def scoring_tools(protocol):
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    root = config_dir()
    config = OmegaConf.load(root / "pdm_scoring" / SCORERS[protocol][0])
    if protocol == "v1":
        simulator = instantiate(config.simulator)
        return simulator.proposal_sampling, simulator, instantiate(config.scorer), None

    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
    policy = OmegaConf.load(root / "common/traffic_agents_policy/log_replay_traffic_agents.yaml")
    return (
        sampling,
        PDMSimulator(sampling),
        PDMScorer(sampling, instantiate(config.config)),
        instantiate(policy.non_reactive, sampling),
    )


def load_cache(path):
    with lzma.open(path, "rb") as stream:
        return pickle.load(stream)


def score_scene(job):
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score

    protocol, token, path, poses = job
    sampling, simulator, scorer, policy = scoring_tools(protocol)
    cache = load_cache(path)
    if protocol == "v1":
        result = pdm_score(cache, Trajectory(poses), sampling, simulator, scorer)
        return dict(token=token, **asdict(result))

    from navsim.common.enums import SceneFrameType

    if cache.scene_type != SceneFrameType.ORIGINAL:
        raise ValueError("Expected an original navtest frame")
    frame, states = pdm_score(
        cache, Trajectory(poses.astype(np.float64)), sampling, simulator, scorer, policy
    )
    if not np.isfinite(states).all():
        raise ValueError("Invalid navtest simulation")
    return dict(
        frame.iloc[0].to_dict(),
        token=token,
        log_name=cache.log_name,
        frame_type=cache.scene_type,
        start_time=cache.timepoint.time_s,
        ego_simulated_states=states,
    )


def aggregate(protocol, rows):
    import pandas as pd

    frame = pd.DataFrame(rows)
    if protocol == "v2":
        from navsim.planning.script import run_pdm_score_one_stage as official

        mapping = official.infer_start_adjacent_mapping(frame)
        sampling = scoring_tools("v2")[0]
        frame = official.create_scene_aggregators(mapping, frame, sampling)
        missing = frame.loc[frame.two_frame_extended_comfort.isna(), "token"]
        if set(missing) != set(frame.token) - set(mapping):
            raise ValueError("Missing extended comfort on adjacent navtest frames")
        frame = official.compute_final_scores(frame).drop(columns=["frame_type", "pdm_score"])
    if not np.isfinite(frame.score).all() or not frame.token.is_unique:
        raise ValueError("Invalid navtest scores")
    return frame


def read_predictions(path, tokens):
    with np.load(path, allow_pickle=False) as data:
        if data.files != ["navtest_poses"]:
            raise ValueError("Expected only navtest_poses from the PolarFlow evaluation script")
        poses = data["navtest_poses"]
    if poses.shape != (len(tokens), 8, 3) or poses.dtype != np.float32 or not np.isfinite(poses).all():
        raise ValueError("Expected finite FP32 trajectories of shape [N, 8, 3]")
    return dict(zip(sorted(tokens), poses))


def report_score(protocol, scores, path):
    metric = "PDMS" if protocol == "v1" else "EPDMS"
    result = {metric: round(100.0 * float(scores.mean()), 2)}
    with path.open("x") as stream:
        json.dump(result, stream, allow_nan=False)
        stream.write("\n")
    print(f"{metric} {result[metric]:.2f}")


def evaluate(protocol, paths, predictions, output, workers):
    from tqdm import tqdm

    poses = read_predictions(predictions, paths)
    output.mkdir(parents=True, exist_ok=True)
    summary = output / f"{protocol}.json"
    if summary.exists():
        raise FileExistsError(f"Use a fresh output directory for {protocol} results")
    jobs = [(protocol, token, path, poses[token]) for token, path in paths.items()]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        rows = list(tqdm(pool.map(score_scene, jobs, chunksize=8), total=len(jobs), desc=protocol))
    frame = aggregate(protocol, rows)
    if len(frame) != SCENES or set(frame.token) != set(paths):
        raise ValueError("Scoring did not cover the full split")
    report_score(protocol, frame.score, summary)


def main():
    parser = argparse.ArgumentParser(
        description="Score one set of PolarFlow trajectories with NAVSIM v1.1 or v2.2 one-stage.",
    )
    parser.add_argument("--protocol", choices=SCORERS, required=True)
    parser.add_argument("--metric-cache-path", type=Path, required=True)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--check-cache", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or (not args.check_cache and not (args.predictions and args.output)):
        parser.error("Use positive --workers and provide --predictions and --output for scoring")
    paths = check_cache(args.protocol, args.metric_cache_path, scene_filter().tokens)
    if args.check_cache:
        print(f"{args.protocol} navtest cache verified ({len(paths)} scenes)")
    else:
        evaluate(args.protocol, paths, args.predictions, args.output, args.workers)


if __name__ == "__main__":
    main()
