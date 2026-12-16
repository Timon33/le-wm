# Multi-View LeWorldModel

This repository extends [LeWorldModel (LeWM)](https://github.com/lucas-maes/le-wm)
by Maes, Le Lidec, Scieur, LeCun and Balestriero from a single fixed camera to
**multi-view camera setups**. LeWM is a JEPA world model trained end-to-end from
pixels with only two losses: next-embedding prediction and the SIGReg Gaussian
latent regulariser. It is used for planning with CEM-based MPC.

The change is controlled: only the **encoder** changes. It takes `V` synchronised
camera views and produces one latent per timestep. The predictor, action encoder,
training objective and planner are the same as in LeWM.

## What this fork adds

- **Multi-view encoders** (`src/multiview_encoder.py`, selected with `wm.encoder.type`):
  - `cross_view` (default): VGGT-style alternating frame-wise and global
    self-attention over all patch tokens of all views. The per-view camera tokens
    are concatenated and projected to the latent.
  - `cross_view_camera`: like `cross_view`, but the global stage only lets the `V`
    camera tokens attend to each other; patch tokens never attend across views.
  - `cls_bottleneck`: one (or `wm.encoder.num_cls_tokens`) shared CLS token(s)
    gather information across views through a masked attention pattern.
- **Multi-view OGBench Cube environment** (`src/multiview_env.py`): adds
  configurable static and wrist-mounted cameras to the OGBench cube scene. Cameras
  are defined in `config/data/ogb_cube.yaml`.
- **Dataset generation** for that environment (`scripts/generate_dataset.py`).
- **Probes and analysis**: linear probes of physical state on frozen latents
  (`src/latent_probe.py`, logged during training), a frozen-encoder decoder for
  reconstruction and held-out-view synthesis (`src/train_decoder.py`), and
  rollout and attention analysis scripts (see [Scripts](#scripts)).

> [!WARNING]
> `cross_view` and `cross_view_camera` have **identical state dicts**, so a
> checkpoint loads under either type without an error. Always pass the
> `wm.encoder.type` that a checkpoint was trained with.

## Installation

Requires Python 3.10, a CUDA GPU and [uv](https://docs.astral.sh/uv/).

```bash
git clone <this-repo-url> le-wm && cd le-wm
uv venv --python=3.10
source .venv/bin/activate
uv pip install -e '.[test]'
```

Rendering uses MuJoCo. On a headless machine, set `MUJOCO_GL=egl`.

Optionally, log to [Weights & Biases](https://wandb.ai) by running `wandb login`
and setting `wandb.config.entity` / `wandb.config.project` in `config/lewm.yaml`.
To disable logging, pass `wandb.enabled=False`.

## Data

All data and checkpoints live under `$STABLEWM_HOME` (default
`~/.stable_worldmodel`):

```bash
export STABLEWM_HOME=/path/to/storage
```

The default data config (`config/data/ogb_cube.yaml`) expects an HDF5 dataset at
`$STABLEWM_HOME/datasets/ogbench/custom_multiview_expert.h5`, recorded with four
cameras (`front`, `side_left`, `side_right`, `wrist`) at 224×224. Generate it with
the expert policy, using the camera definitions from the same config:

```bash
# Optional: check what every camera sees before a long generation run
python scripts/preview_cameras.py --config config/data/ogb_cube.yaml

python scripts/generate_dataset.py \
    --config config/data/ogb_cube.yaml \
    --dataset_type expert \
    --episodes 10000 \
    --num_envs 8 \
    --seed 0 \
    --cache_dir "$STABLEWM_HOME/datasets/ogbench" \
    --dataset_name custom_multiview_expert
```

The number of episodes is your choice: storage grows linearly with it. The
dataset used for the original experiments was about 350 GB. Inspect a dataset
with `scripts/visualize_dataset.py`.

The original single-view LeWM datasets and checkpoints (PushT, Cube, TwoRoom,
Reacher) are available from the upstream
[Hugging Face collection](https://huggingface.co/collections/quentinll/lewm).

## Training

There is one Hydra entry point, `main.py`. The config lives in `config/lewm.yaml`;
override any key on the command line.

```bash
# multi-view world model (4 views, cross-view encoder)
python main.py +task=train run_name=cv wm.encoder.type=cross_view

# camera-token-only cross-view attention
python main.py +task=train run_name=cvc wm.encoder.type=cross_view_camera

# shared CLS bottleneck
python main.py +task=train run_name=clsbn wm.encoder.type=cls_bottleneck

# single-view baseline: front camera only
python main.py +task=train run_name=baseline wm.encoder.type=cls_bottleneck \
    data.dataset.keys_to_merge.pixels=pixels.front_pixels \
    '~data.cameras.side_right_pixels' '~data.cameras.side_left_pixels' '~data.cameras.wrist_pixels'
```

`wm.num_views` is inferred from the dataset. Checkpoints are written to
`$STABLEWM_HOME/checkpoints/<run_name>/`. Useful knobs:

- `num_workers` (default 48): training is dataloader-bound, so set it near your
  CPU core count, e.g. `num_workers=8` on a workstation.
- `loader.batch_size` (default 32, about 14 GB of GPU memory).
- `trainer.max_epochs`, `optimizer.lr`, `loss.sigreg.weight`.

`scripts/mem_probe.py` estimates peak GPU memory per batch size before a long run.

## Planning evaluation

Evaluation runs CEM-based MPC in the multi-view cube environment and reports
success rate. `data.policy` must be set to something other than `random`;
otherwise the planner is skipped and actions are random, which gives a useful
floor. The checkpoint is always loaded from
`$STABLEWM_HOME/checkpoints/<run_name>/lewm_weights.ckpt`. The value of
`data.policy` only names the output folder.

```bash
python main.py +task=eval run_name=cvc wm.encoder.type=cross_view_camera \
    data.policy=lewm_weights eval.num_eval=100
```

Evaluate the single-view baseline with the same front-camera overrides as in
training. `scripts/run_comparison_evals.sh` evaluates several runs on exactly
the same task sample, so their rollout videos line up episode by episode.

`scripts/eval_task_diagnostics.py` measures how many evaluation episodes are
already solved at `t=0`. With the default `eval.goal_offset_steps=25`, this is a
large share, so compare success rates against the random-policy floor.

## Decoder probe

A light decoder is trained on top of a **frozen** pretrained encoder, either to
reconstruct a seen view or to synthesise a held-out one. The held-out view
measures how much scene geometry survives in the latent.

```bash
# reconstruct the front view from the 4-view latent
python main.py +task=train_decoder run_name=cvc_dec +pretrained_run_name=cvc \
    wm.encoder.type=cross_view_camera

# novel-view synthesis: dataset with an extra, never-seen camera (index 4)
python main.py +task=train_decoder run_name=cvc_novel +pretrained_run_name=cvc \
    wm.encoder.type=cross_view_camera data=ogb_cube_novel_view decoder.target_view=4
```

The novel-view dataset (`multiview_novel_view`) is generated like the main one,
with `--config config/data/ogb_cube_novel_view.yaml --dataset_name multiview_novel_view`.

## Scripts

| Script | Purpose |
|---|---|
| `generate_dataset.py` | Record a multi-view dataset with an expert, noisy or play policy |
| `generate_branching_dataset.py` | Short episodes that all branch from one shared initial state |
| `preview_cameras.py` | Render one frame from every configured camera |
| `visualize_dataset.py` | Render episodes of an `.h5` dataset to MP4, one tile per camera |
| `mem_probe.py` | Estimate GPU memory vs. batch size for the training step |
| `run_comparison_evals.sh` | Task-aligned evaluation of several checkpoints |
| `eval_task_diagnostics.py` | Count evaluation episodes that are trivially solved at `t=0` |
| `make_comparison_video.py` | Stitch per-model rollouts into one side-by-side video |
| `make_decoder_comparison_video.py` | Side-by-side novel-view decoder video |
| `probe_imagination.py` / `plot_probe_imagination.py` | Linear-probe accuracy vs. imagination (rollout) horizon |
| `latent_error_accumulation.py` / `plot_latent_error_accumulation.py` | Relative latent rollout error vs. horizon |
| `encoder_attention_maps.py` | Camera-token → patch attention maps of the cross-view encoders |

Each script documents its arguments in its docstring and with `--help`. Figures
and CSVs are written to `figures/` by default.

## Repository layout

```
main.py              Hydra entry point (train | train_decoder | eval)
config/              lewm.yaml (model, training, eval), data/, solver/, launcher/
src/jepa.py          JEPA world model: encode, predict, rollout
src/module.py        Encoder wrapper, predictor, action embedder, SIGReg, decoder
src/multiview_encoder.py   cross_view / cross_view_camera / cls_bottleneck ViTs
src/multiview_env.py       multi-camera OGBench cube environment
src/train.py         world-model training (PyTorch Lightning + stable-pretraining)
src/train_decoder.py frozen-encoder decoder probe
src/eval.py          CEM-MPC planning evaluation
src/latent_probe.py  linear probes of physical state
scripts/             data generation, analysis and visualisation
tests/               unit tests (pytest tests)
```

## Tests

```bash
pytest tests
```

## Citation

This code builds on LeWorldModel. If you use it, please cite the original paper:

```bibtex
@article{maes_lelidec2026lewm,
  title={LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels},
  author={Maes, Lucas and Le Lidec, Quentin and Scieur, Damien and LeCun, Yann and Balestriero, Randall},
  journal={arXiv preprint arXiv:2603.19312},
  year={2026}
}
```

The cross-view encoder follows VGGT
([Wang et al., CVPR 2025](https://arxiv.org/abs/2503.11651)). The codebase uses
[stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) and
[stable-pretraining](https://github.com/galilai-group/stable-pretraining).

## License

MIT. See [LICENSE](LICENSE).
