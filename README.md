<h1 align="center">PolarFlow: World-Guided Reinforcement Learning via Attraction and Repulsion for One-Step Driving Policies</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2612.50734"><img src="https://img.shields.io/badge/arXiv-2612.50734-b31b1b" alt="arXiv:2612.50734"></a>
  <a href="https://huggingface.co/wyhatm/PolarFlow"><img src="assets/huggingface.svg" alt="Hugging Face models"></a>
  <a href="https://polarflow-drive.github.io/"><img src="https://img.shields.io/badge/Project-Page-007ACC" alt="Project Page"></a>
</p>

PolarFlow predicts one four-second driving trajectory from four frames of front and side camera views, ego motion and a navigation command. The World Expert encodes the scene. The Action Expert uses this context to predict controls in one step, which the planner integrates into eight poses.

## Inference & Evaluation

This release supports inference with V-JEPA 2.1 and DINOv3 and includes evaluation scripts for NAVSIM v1.1 and v2.2.

## NAVSIM navtest results

Single-plan results reported in the paper using V-JEPA 2.1 ViT-B.

| Model | v1.1 PDMS ↑ | Test EPDMS ↑ | Checkpoint |
|:---|---:|---:|:---|
| PolarFlow (SFT) | 91.33 | 91.66 | `polarflow_sft.pt` |
| **PolarFlow (RL)** | **93.76** | **93.00** | `polarflow_rl.pt` |

## Checkpoints across benchmarks

The [released weights](https://huggingface.co/wyhatm/PolarFlow) include the same checkpoints used for the zero-shot results reported in the paper. We used the V-JEPA 2.1 and DINOv3 SFT checkpoints on nuScenes and the NAVSIM SFT and RL checkpoints on both HUGSIM and WorldEngine.

**For each model variant, use the same weights across benchmarks. You do not need to select a different checkpoint for each test set.**

## Run inference

Install the package from the repository root and download a planner from [Hugging Face](https://huggingface.co/wyhatm/PolarFlow).

```bash
python -m pip install -e '.[eval]'
hf download wyhatm/PolarFlow polarflow_rl.pt --local-dir weights
python -m polarflow.weights weights/polarflow_rl.pt --stage rl
```

Follow the [setup guide](docs/navtest.md) for the NAVSIM devkit, test data and all four checkpoint filenames. To generate trajectories without scoring, run

```bash
PYTHONPATH="$NAVSIM_V1_ROOT" python -m polarflow.predict_navtest \
    --checkpoint weights/polarflow_rl.pt --stage rl \
    --data-root "$OPENSCENE_DATA_ROOT" --output runs/predictions.npz
```

## Evaluate on NAVSIM

After downloading the RL checkpoint above and preparing both [metric caches](docs/navtest.md#4-evaluate-the-models), download the SFT checkpoint and evaluate both planners.

```bash
hf download wyhatm/PolarFlow polarflow_sft.pt --local-dir weights
bash scripts/navtest.sh --check-cache
bash scripts/navtest.sh sft
bash scripts/navtest.sh rl
```

Each planner generates one trajectory per scene. Both devkits score the same trajectories. Results are saved to `runs/navtest/<stage>/v1.json` and `v2.json`.

## ToDo

- [ ] **Data & Train (SFT)** — Coming soon!
- [ ] **Train (RL)** — Coming soon!

## Citation

```bibtex
@misc{wei2026polarflowworldguidedreinforcementlearning,
      title={PolarFlow: World-Guided Reinforcement Learning via Attraction and Repulsion for One-Step Driving Policies},
      author={Yuhao Wei and Ze Xu and Delin Ouyang and Chen Yang and Rende Cheng and Yingchen Wang and Jie Li and Gang He and Zhanhua Zhang and Guofa Li},
      year={2026},
      eprint={2612.50734},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.50734},
}
```

## Acknowledgments

We thank the teams behind [NAVSIM](https://github.com/autonomousvision/navsim), [nuScenes](https://github.com/nutonomy/nuscenes-devkit), [HUGSIM](https://github.com/hyzhou404/HUGSIM), [WorldEngine](https://github.com/OpenDriveLab/WorldEngine), [WA-JEPA](https://github.com/AFARI-Research/WA-JEPA), and [DriveVA](https://github.com/xiaomi-mlab/DriveVA) for sharing their work with the community.

## License

PolarFlow source code is licensed under [Apache-2.0](LICENSE). Bundled V-JEPA 2.1 components retain their [MIT](polarflow/vendor/vjepa2/LICENSE) and [Apache-2.0](polarflow/vendor/vjepa2/APACHE-LICENSE) license notices.
