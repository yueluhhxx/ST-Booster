# ST-Booster: An Iterative SpatioTemporal Perception Booster for Vision-and-Language Navigation in Continuous Environments

Lu Yue, Dongliang Zhou, Liang Xie, Erwei Yin, Feitian Zhang

[[arXiv 2504.09843](https://arxiv.org/abs/2504.09843)]

<p align="center">
  <img src="assets/framework.png" width="100%" alt="ST-Booster framework">
</p>

*Framework (Fig. 2 of the paper).* ST-Booster has three modules.
**HSTE** (Hierarchical SpatioTemporal Encoding) keeps a global topological graph for
long-term memory and a local grid map for short-term detail.
**MGAF** (Multi-Granularity Aligned Fusion) fuses the two maps (Cell2Node / Node2Cell) and
aligns them with the instruction.
**VGWG** (Value-Guided Waypoint Generation) predicts Guided Attention Heatmaps (GAHs) that
shift candidate waypoints toward instruction-relevant regions.
The representation is refined by three pretraining tasks: masked language modelling (MLM),
hybrid single action prediction (HSAP) and GAH prediction (GAHP).

This repository contains the code for offline pretraining, online fine-tuning and
evaluation on R2R-CE, together with released checkpoints and the exact commands that
produce the numbers below.

## Results on R2R-CE

All rows use the same released navigation checkpoint, low-level control for backtracking
(no teleport), and the complete splits. `--mode` refers to `scripts/eval_r2rce.sh`.

**val_unseen (1,839 episodes)**

| | TL | NE ↓ | OSR ↑ | SR ↑ | SPL ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paper, Table I | 13.14 | 4.77 | 68 | 61 | 50 |
| Released checkpoints, `--mode best` | 14.81 | 4.51 | 69.44 | **60.63** | 49.09 |
| Released checkpoints, `--mode single` | 14.34 | 4.53 | 68.35 | 60.09 | 49.73 |
| Released checkpoints, `--mode horizon` | 13.25 | 4.57 | 66.72 | 59.54 | 50.64 |
| Released checkpoints, `--mode baseline` | 12.65 | 4.61 | 65.63 | 59.11 | 50.57 |

**val_seen (778 episodes)**

| | TL | NE ↓ | OSR ↑ | SR ↑ | SPL ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paper, Table I | 13.29 | 3.71 | 77 | 69 | 59 |
| Released checkpoints, `--mode best` | 13.88 | 2.93 | 81.36 | 74.42 | 63.01 |
| Released checkpoints, `--mode baseline` | 12.28 | 3.07 | 77.76 | 72.11 | 63.72 |

Please read these numbers with the following in mind.

- The released checkpoints were retrained with the code in this repository
  (pretraining from LXMERT, then online fine-tuning). The best val_unseen SR we measure
  is 60.63, i.e. 0.4 below the 61 reported in the paper, and it costs path efficiency:
  `--mode best` explores more (OSR +3.8) and SPL drops from 50.57 to 49.09.
  `--mode horizon` is the setting that improves SR without lowering SPL.
- The navigation checkpoint was selected on a fixed 200-episode subset of val_seen, so
  its val_seen numbers are slightly optimistic.
- How each setting was chosen, how often val_unseen was used, and what did not work are
  documented in [docs/REPRODUCTION.md](docs/REPRODUCTION.md).

<p align="center">
  <img src="assets/gah_visualization.png" width="100%" alt="GAH visualisation">
</p>

*GAH predictions and their effect on candidate waypoints (Fig. 4 of the paper).*

<p align="center">
  <img src="assets/qualitative.png" width="100%" alt="Qualitative navigation examples">
</p>

*Navigation examples in unseen environments with predicted and ground-truth GAHs (Fig. 3 of the paper).*

## Installation

Tested with Python 3.8, PyTorch 2.0.1 (CUDA 11.7), habitat-sim 0.1.7 and habitat-lab 0.1.7
on A100 GPUs.

```bash
conda create -n stbooster python=3.8 -y
conda activate stbooster

# simulator
conda install -c aihabitat -c conda-forge habitat-sim=0.1.7 headless
git clone --branch v0.1.7 https://github.com/facebookresearch/habitat-lab.git
cd habitat-lab
pip install -r requirements.txt
pip install -r habitat_baselines/rl/requirements.txt
pip install -r habitat_baselines/rl/ddppo/requirements.txt
python setup.py develop --all
cd ..

# this repository
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu117
pip install torch-scatter -f https://data.pyg.org/whl/torch-2.0.1+cu117.html
pip install -r requirements.txt
```

## Data

Everything lives under `data/` and `bert_config/` in the repository root (both are
git-ignored; symbolic links work).

```
ST-Booster/
├── bert_config/bert-base-uncased/{config.json,vocab.txt}
├── checkpoints/                              # released weights, see below
└── data/
    ├── scene_datasets/mp3d/{scene}/{scene}.glb
    ├── datasets/
    │   ├── R2R_VLNCE_v1-2_preprocessed/          # ground-truth paths for nDTW, envdrop
    │   └── R2R_VLNCE_v1-2_preprocessed_BERTidx/  # train / val_seen / val_unseen / test
    ├── wp_pred/check_cwp_bestdist_hfov90         # candidate waypoint predictor
    ├── ddppo-models/gibson-2plus-resnet50.pth    # depth encoder
    └── pretrain/                                 # offline pretraining only
        ├── datasets/R2R/annotations/pretrain_map/R2R_{train,prevalent_aug_train,val_seen,val_unseen}_enc.jsonl
        ├── datasets/R2R/annotations/scanvp_candview_relangles.json
        ├── datasets/R2R/connectivity/
        ├── datasets/pretrained/LXMERT/model_LXRT.pth
        └── img_features/{CLIP-ViT-B-16-views-habitat,ddppo_resnet50_depth_features,vit_b16_224_clip_patch_habitat,depth_14x14}.hdf5
```

- **Scenes**: Matterport3D, obtained through the [official request form](https://niessner.github.io/Matterport/).
- **R2R-CE episodes, BERT-tokenised episodes, waypoint predictor, depth encoder,
  `bert_config`**: the same files as [ETPNav](https://github.com/MarSaKi/ETPNav); follow
  its data preparation section. The original data are from
  [VLN-CE](https://github.com/jacobkrantz/VLN-CE) and
  [Discrete-Continuous-VLN](https://github.com/YicongHong/Discrete-Continuous-VLN).
- **Pretraining annotations, Habitat image features and the LXMERT initialisation**: the
  same files as the R2R-CE pretraining of [BEVBert](https://github.com/MarSaKi/VLN-BEVBert).
- The CLIP ViT-B/16 image encoder weights are downloaded to `~/.cache/clip` by the bundled CLIP module on first use.

## Checkpoints

Download the three files from the
[Releases page](https://github.com/yueluhhxx/ST-Booster/releases) into `checkpoints/`
and verify them with `sha256sum -c checkpoints/SHA256SUMS`.

| File | Size | What it is |
| --- | ---: | --- |
| `stbooster_pretrain.pt` | 1.06 GB | Offline pretraining weights (step 114,000). Initialises the policy and serves as the frozen GAH generator. |
| `stbooster_r2rce_nav.pth` | 1.35 GB | Navigation policy, 20,000 online fine-tuning steps with GAH and occupancy in the loop. |
| `stbooster_r2rce_second_opinion.pth` | 1.35 GB | Navigation policy from an independent fine-tuning run (16,000 steps). Only used by `--mode best` to give a second opinion on STOP. |

## Evaluation

```bash
# best configuration, val_unseen, 8 GPUs (about 10 minutes on 8 A100)
bash scripts/eval_r2rce.sh --mode best --split val_unseen --gpus 0,1,2,3,4,5,6,7

# single GPU
bash scripts/eval_r2rce.sh --mode best --split val_unseen --gpus 0

# other modes / split
bash scripts/eval_r2rce.sh --mode single   --split val_unseen --gpus 0,1,2,3,4,5,6,7
bash scripts/eval_r2rce.sh --mode horizon  --split val_unseen --gpus 0,1,2,3,4,5,6,7
bash scripts/eval_r2rce.sh --mode baseline --split val_seen   --gpus 0,1,2,3
```

Set `PYTHON=/path/to/python` if `python` is not the environment above. Per-episode
results are written to `data/logs/eval_results/<exp-name>/`, the log to
`data/logs/<exp-name>.log`, and a summary is printed at the end. Use `--exp-name` to
keep several runs. Two runs can be compared episode by episode with

```bash
python tools/compare_runs.py data/logs/eval_results/RUN_A data/logs/eval_results/RUN_B
```

The reported numbers use 8 GPUs × 2 environments. A different number of GPUs changes
how episodes are batched; this can flip a handful of episodes through floating-point
differences in padding, so expect agreement to about ±0.1 SR.

What the modes do (all of them use GAH with weight 1e-5, a depth occupancy mask on the
waypoint heatmap and an early-STOP margin of −0.3):

| Mode | Planning steps | 500-action budget | STOP deferral |
| --- | ---: | :---: | --- |
| `baseline` | 15 | – | – |
| `horizon` | 20 | ✓ | – |
| `single` | 20 | ✓ | once, when the policy's own STOP margin is below 0.5 |
| `best` | 20 | ✓ | once, when the second-opinion checkpoint's STOP margin is below 0.5 |

*STOP deferral*: instead of stopping, the agent moves once more to its best candidate;
at termination it still returns to the visited node with the highest STOP probability,
so the original position remains a candidate. In `best`, the navigation checkpoint
chooses every action; the second checkpoint only says whether it agrees with a STOP.
The policy never receives goal positions, reference paths or metrics.

To evaluate your own checkpoint, add `--nav-ckpt path/to/best.pth` (and
`--pretrain-ckpt` if you pretrained your own model).

## Training

### 1. Offline pretraining

```bash
bash scripts/train_pretrain.sh --smoke                       # 3 steps on one GPU, checks the pipeline
bash scripts/train_pretrain.sh --gpus 0,1,2,3,4,5,6,7        # 200,000 steps, global batch 64
```

MLM, HSAP and GAHP are trained jointly from the LXMERT initialisation with an 11×11 grid
map at 1 m and a 55×55 GAH at 0.2 m. The checkpoint with the best val-unseen fused
action accuracy is kept at `data/logs/pretrain/main/ckpts/best_model.pt`
(`--resume` continues from it). The released `stbooster_pretrain.pt` is step 114,000 of
this schedule.

### 2. Online fine-tuning

```bash
bash scripts/train_finetune.sh --smoke --gpus 0                                  # 2 steps + tiny validation
bash scripts/train_finetune.sh --recipe gah_occ --gpus 0,1,2,3,4,5,6,7           # released navigation checkpoint
bash scripts/train_finetune.sh --recipe plain   --gpus 0,1,2,3,4,5,6,7           # second-opinion checkpoint
```

Both recipes run 20,000 steps with 8 GPUs × 2 environments (global batch 16, lr 1e-5,
about 40–60 hours on 8 A100) starting from `checkpoints/stbooster_pretrain.pt`
(`--pretrain-ckpt` to use your own). Every 2,000 steps the candidate is validated on a
fixed, scene-balanced 200-episode subset and only the best checkpoint is kept at
`data/logs/checkpoints/<exp-name>/best.pth`.

| Recipe | GAH while training | Occupancy mask | Waypoint augmentation | Backtracking while training | Teacher decay |
| --- | :---: | :---: | --- | --- | ---: |
| `gah_occ` | ✓ | ✓ | corrected front sector | teleport | 2,000 steps |
| `plain` | – (validation only) | – | original | low-level control | 3,000 steps |

Validation always uses low-level control. The selection split defaults to val_seen
(`--select-split`). The released second-opinion checkpoint is the one exception: it was
selected on a 200-episode val_unseen subset; see
[docs/REPRODUCTION.md](docs/REPRODUCTION.md) for what that implies.

### 3. Evaluate the result

```bash
bash scripts/eval_r2rce.sh --mode horizon --split val_unseen --gpus 0,1,2,3,4,5,6,7 \
  --nav-ckpt data/logs/checkpoints/stbooster_finetune_gah_occ/best.pth --exp-name my_run
```

## Repository layout

```
run.py                         entry point (train / eval / inference)
run_r2r/stbooster_r2rce.yaml   experiment configuration
vlnce_baselines/               online policy, trainer, waypoint predictor, GAH model
habitat_extensions/            VLN-CE task, sensors and measures for Habitat
pretrain/                      offline pretraining (MLM, HSAP, GAHP)
scripts/                       eval_r2rce.sh, train_pretrain.sh, train_finetune.sh
tools/                         result summaries, paired comparison, checkpoint stripping, analysis
tests/                         CPU unit tests for geometry, occupancy and stopping helpers
docs/REPRODUCTION.md           training details, evaluation protocol, ablations, negative results
```

## Citation

```bibtex
@article{yue2025stbooster,
  title   = {ST-Booster: An Iterative SpatioTemporal Perception Booster for Vision-and-Language Navigation in Continuous Environments},
  author  = {Yue, Lu and Zhou, Dongliang and Xie, Liang and Yin, Erwei and Zhang, Feitian},
  journal = {arXiv preprint arXiv:2504.09843},
  year    = {2025}
}
```

## Acknowledgements

This code builds on [ETPNav](https://github.com/MarSaKi/ETPNav),
[BEVBert](https://github.com/MarSaKi/VLN-BEVBert),
[VLN-CE](https://github.com/jacobkrantz/VLN-CE),
[Discrete-Continuous-VLN](https://github.com/YicongHong/Discrete-Continuous-VLN),
[Habitat](https://github.com/facebookresearch/habitat-lab) and
[CLIP](https://github.com/openai/CLIP). The figures are from the paper.
