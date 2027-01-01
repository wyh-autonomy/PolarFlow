# NAVSIM navtest inference and evaluation

[Overview](../README.md)

## 1. Install the devkits

For inference, use NAVSIM v1.1 and the OpenScene test data. To calculate both scores, also install v2.2 in a separate checkout and prepare both metric caches. Skip the clone commands for any checkout you already have at the specified revision.

```bash
export NAVSIM_V1_ROOT=/data/devkits/navsim-v1
export NAVSIM_V2_ROOT=/data/devkits/navsim-v2

git clone --no-checkout https://github.com/autonomousvision/navsim.git "$NAVSIM_V1_ROOT"
git -C "$NAVSIM_V1_ROOT" switch --detach 3e8291bfa89ff247231e0227778840cd0a036896
git clone --no-checkout https://github.com/autonomousvision/navsim.git "$NAVSIM_V2_ROOT"
git -C "$NAVSIM_V2_ROOT" switch --detach 359c7f72304bfa8273e754224a213d3751bd2340
```

Install the [NAVSIM dependencies](https://github.com/autonomousvision/navsim/blob/359c7f72304bfa8273e754224a213d3751bd2340/docs/install.md) and nuPlan devkit 1.2 on Linux, then install the matching CUDA builds of PyTorch and torchvision.

```bash
python -m pip install torch==2.4.1 torchvision==0.19.1
python -m pip install -e '.[eval]'
```

## 2. Download a planner

Each [checkpoint](https://huggingface.co/wyhatm/PolarFlow) contains the visual backbone and planner. Set `--stage` to the variant listed for that file.

| Backbone | SFT (`sft`) | RL (`rl`) |
|:---|:---|:---|
| V-JEPA 2.1 ViT-B | `polarflow_sft.pt` | `polarflow_rl.pt` |
| DINOv3 ViT-B/16 | `polarflow_dino_sft.pt` | `polarflow_dino_rl.pt` |

To download and check one planner, run

```bash
hf download wyhatm/PolarFlow polarflow_rl.pt --local-dir weights
python -m polarflow.weights weights/polarflow_rl.pt --stage rl --backbone vjepa
```

## 3. Generate predictions

Follow the [OpenScene test data instructions](https://github.com/autonomousvision/navsim/blob/3e8291bfa89ff247231e0227778840cd0a036896/docs/install.md). Set the following paths for your machine. The dataset root must contain `navsim_logs/test/` and `sensor_blobs/test/`. The planner reads `cam_f0`, `cam_l0` and `cam_r0`.

```bash
export OPENSCENE_DATA_ROOT=/data/navsim/dataset
export NUPLAN_MAPS_ROOT="$OPENSCENE_DATA_ROOT/maps"
export NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export NAVSIM_EXP_ROOT=/data/navsim/exp
```

For predictions alone, run the command below. For both predictions and scores, go directly to the next section.

```bash
PYTHONPATH="$NAVSIM_V1_ROOT" python -m polarflow.predict_navtest \
    --checkpoint weights/polarflow_rl.pt --stage rl \
    --data-root "$OPENSCENE_DATA_ROOT" --output runs/predictions.npz
```

The `navtest_poses` array contains eight poses per scene in sorted scene-token order. Each pose gives local x and y in meters and heading in radians. The sampling interval is 0.5 seconds. Use a new output file for each run.

## 4. Evaluate the models

```bash
export NAVSIM_V1_METRIC_CACHE="$NAVSIM_EXP_ROOT/metric_cache_navtest"
export NAVSIM_V2_METRIC_CACHE="$NAVSIM_EXP_ROOT/metric_cache_navtest_one_stage"
```

Use a separate official NAVSIM `navtest` metric cache for each version. If you already have both, point the variables above to the existing directories and skip cache generation. Only load logs and caches from trusted sources.

To build a missing cache, run the corresponding command below using a new output directory.

```bash
NAVSIM_DEVKIT_ROOT="$NAVSIM_V1_ROOT" PYTHONPATH="$NAVSIM_V1_ROOT" \
python -m navsim.planning.script.run_metric_caching \
    train_test_split=navtest \
    cache.cache_path="$NAVSIM_V1_METRIC_CACHE"

NAVSIM_DEVKIT_ROOT="$NAVSIM_V2_ROOT" PYTHONPATH="$NAVSIM_V2_ROOT" \
python -m navsim.planning.script.run_metric_caching \
    train_test_split=navtest \
    metric_cache_path="$NAVSIM_V2_METRIC_CACHE"
```

Check the caches, then run the command for a planner you have downloaded. To supply a local checkpoint, pass its path as the second argument to [scripts/navtest.sh](../scripts/navtest.sh).

```bash
bash scripts/navtest.sh --check-cache
bash scripts/navtest.sh sft
bash scripts/navtest.sh rl
```

Use a separate output directory for the DINOv3 planners.

```bash
OUTPUT_ROOT=runs/navtest_dino bash scripts/navtest.sh sft weights/polarflow_dino_sft.pt
OUTPUT_ROOT=runs/navtest_dino bash scripts/navtest.sh rl weights/polarflow_dino_rl.pt
```

Each planner derives its initial noise from the scene token and generates one FP32 trajectory with a single Euler step. Both scorers use the same predictions.

Read PDMS from `v1.json` and EPDMS from `v2.json` under `$OUTPUT_ROOT/<stage>/`. The default output root is `runs/navtest`. Set `OUTPUT_ROOT` to a fresh directory for another run. Use `CUDA_VISIBLE_DEVICES` to select a GPU.
