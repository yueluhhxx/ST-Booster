# Reproduction notes

This document records how the released checkpoints were trained, how the inference
settings were chosen, what the numbers in the README do and do not show, and what was
tried without success.

## 1. Code relative to the initial commit

The release is built on the initial public commit (`2752cbd`). The changes are:

- **Fixes needed to run.** The pretraining script missed an optional semantic-label
  dependency and a configuration key; the fine-tuning script had a syntax error and
  imported missing modules; the online model was initialised from PREVALENT instead of
  the ST-Booster pretraining weights. The online model now refuses to start unless the
  pretraining checkpoint covers the encoders and all GAH / fusion heads.
- **Best-only checkpointing.** Pretraining keeps the step with the best val-unseen
  fused action accuracy (`pretrain/train_best_only.py`). Online fine-tuning validates a
  candidate every 2,000 steps in a separate process on a fixed, scene-balanced
  200-episode subset and keeps only the best (`best.pth`, `best_meta.json`).
- **Training.** BF16 autocast; gradients averaged across GPUs once per rollout
  (`ST_DDP_MANUAL_SYNC=1`) because the rollout graph changes from step to step; a
  per-rollout cache for the teacher's geodesic queries (`ST_CACHE_TEACHER_GEODESICS=1`);
  the frozen GAH generator runs in FP32 without gradients.
- **Waypoint augmentation.** The original front-sector sampling was offset by 15°.
  `ST_FIX_WAYPOINT_AUG=1` corrects it (used by the `gah_occ` recipe).
- **Occupancy mask.** Four low depth views at the current pose give a goal-free
  120-heading × 12-range free-space mask that softly lowers blocked waypoint cells before
  NMS (`ST_OCC_WAYPOINT=1`, `ST_OCC_DELTA=1e-4`).
- **Inference options** (all off unless set): early STOP margin, planning horizon with a
  500-action budget, STOP deferral, second-opinion checkpoints, analysis traces.

Two properties of the original implementation are kept on purpose, because changing
them did not help on val_seen:

- GAHP scales the heatmap peak and its MSE loss by 10 relative to the equation in the
  paper.
- At inference the GAH peak is converted to a bearing with row/column swapped.
  `ST_GAH_CORRECT_POLAR=1` enables the corrected mapping; on the complete val_seen split
  it scored 69.67 SR against 70.69 for the original mapping (second-opinion checkpoint).

## 2. How the released checkpoints were trained

| Checkpoint | Recipe | Selected at | Selection data | Selection score |
| --- | --- | ---: | --- | --- |
| `stbooster_pretrain.pt` | `scripts/train_pretrain.sh`, 200,000-step schedule, global batch 64 | step 114,000 | val-unseen split of the offline pretraining data | fused action accuracy 0.780, GAH MSE 0.139 |
| `stbooster_r2rce_nav.pth` | `scripts/train_finetune.sh --recipe gah_occ` | step 20,000 | 200 val_seen episodes | SR 74.0, SPL 66.0 |
| `stbooster_r2rce_second_opinion.pth` | `--recipe plain` (with standard DDP gradient averaging) | step 16,000 | 200 **val_unseen** episodes | SR 59.5, SPL 49.8 |

The released files contain weights only; optimiser and RNG state were removed with
`tools/strip_checkpoint.py`. Evaluating the stripped files reproduces the original runs
episode by episode on val_seen and val_unseen.

On the complete val_seen split with low-level control, the navigation checkpoint scores
72.11 SR / 63.72 SPL and the second-opinion checkpoint 70.69 / 62.89 (`baseline` mode).

## 3. Inference settings

All settings use GAH with weight 1e-5, the occupancy mask with δ = 1e-4, an early STOP
when STOP is within 0.3 logits of the best continuation (after three steps), low-level
control for backtracking, sliding enabled, and the rule "at termination, go to the
visited node with the highest STOP probability".

1. **Horizon 20 with a 500-action budget** (`IL.max_traj_len 20`,
   `ST_MAX_LOWLEVEL_STEPS=500`). The original evaluation cut every episode at 15
   planning steps; such episodes succeed only about 26% of the time on val_seen. The
   horizon is extended and the official limit of 500 low-level actions is enforced
   instead: before each move the agent bounds the number of actions from its own map and
   stops if the move does not fit. No episode exceeds 500 actions (two do in `baseline`
   on val_unseen).
2. **Self-margin STOP deferral** (`ST_STOP_VETO_MARGIN=0.5`, `ST_STOP_VETO_MAX=1`).
   When STOP leads the best continuation by less than 0.5 logits, the agent moves once
   more instead of stopping; at most once per episode.
3. **Second-opinion STOP deferral** (`ST_ENSEMBLE_CKPTS=<ckpt>`, `ST_ENSEMBLE_SHADOW=1`,
   `ST_STOP_VETO_SHADOW_MARGIN=0.5`). The navigation checkpoint chooses every action.
   A second, independently fine-tuned checkpoint maintains its own embeddings on the same
   topological map and only reports its own STOP margin; a STOP is deferred once when
   that margin is below 0.5. The frozen RGB and depth encoders are identical in both
   checkpoints (checked tensor by tensor at load time), so the extra cost is one
   panorama and one navigation forward pass per step.

`horizon` = 1, `single` = 1 + 2, `best` = 1 + 3.

### val_unseen (1,839 episodes, 8 GPUs × 2 environments)

| Mode | SR | SPL | OSR | NE | Episodes gained / lost vs `baseline` | 95% CI of ΔSR | 95% CI of ΔSPL |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| `baseline` | 59.11 | 50.57 | 65.63 | 4.61 | – | – | – |
| `horizon` | 59.54 | 50.64 | 66.72 | 4.57 | +20 / −12 (p = 0.22) | [−0.16, +1.03] | [−0.13, +0.26] |
| deferral 2 without 1 | 59.43 | 49.64 | 66.99 | 4.59 | +29 / −23 (p = 0.49) | [−0.44, +1.09] | [−1.60, −0.28] |
| `single` | 60.09 | 49.73 | 68.35 | 4.53 | +54 / −36 (p = 0.07) | [−0.05, +1.96] | [−1.55, −0.14] |
| `best` | 60.63 | 49.09 | 69.44 | 4.51 | +63 / −35 (p = 0.006) | [+0.44, +2.56] | [−2.33, −0.65] |

p-values are two-sided exact sign tests on the discordant episodes; intervals are paired
bootstrap intervals. Deferral buys success with path length: the mean trajectory grows
from 12.65 m to 14.81 m and nDTW falls from 62.24 to 59.78 in `best`.

### Development splits

val_seen (778 episodes, 4 GPUs):

| Mode | SR | SPL | Gained / lost vs `baseline` |
| --- | ---: | ---: | --- |
| `baseline` | 72.11 | 63.72 | – |
| `horizon` | 72.49 | 63.90 | +6 / −3 |
| `single` | 73.78 | 63.50 | +22 / −9 (p = 0.029) |
| `best` | 74.42 | 63.01 | +27 / −9 (p = 0.004) |

`envdrop_dev` (3,000 EnvDrop episodes: training scenes, speaker-generated instructions
the policy was not fine-tuned on; built by `tools/build_envdrop_dev.py`, 8 GPUs):

| Mode | SR | SPL | Gained / lost vs `baseline` |
| --- | ---: | ---: | --- |
| `baseline` | 33.13 | 28.08 | – |
| `horizon` | 33.57 | 28.22 | +26 / −13 |
| `single` | 34.53 | 28.35 | +77 / −35 (p < 0.001) |
| `best` | 35.30 | 28.65 | +99 / −34 (p < 0.001) |

With a single deferral the trajectory equals the non-deferral run until the first STOP
decision, so any rule "defer if c(label-free features at that decision)" can be
synthesised exactly from one baseline run and one run that defers everything
(`tools/analysis/`). On the two development splits together, deferring was worth
+50 / −17 episodes when both checkpoints were unsure (margin < 0.5), +44 / −11 when only
the second opinion was unsure, +17 / −12 when only the navigation checkpoint was unsure,
and +69 / −44 with the largest SPL loss when both were confident. The second-opinion
rule selects the first two groups. The SR gain is flat for thresholds between 0.25 and
1.0.

**The development splits overestimate the gain on val_unseen.** Deferral gave
+1.0 to +1.8 SR with SPL changes between −0.7 and +0.5 on the development splits, and
+0.3 to +1.1 SR with −0.9 to −1.6 SPL on val_unseen. Both development splits are in
training scenes. The horizon change transferred as measured.

## 4. Evaluation protocol

- **No ground truth in the decision path.** The policy receives observations, the
  instruction, its own topological map and its own action count. Goal position,
  reference path, distance to goal and success are read only by the training teacher
  and by the optional analysis trace (`ST_DIAG_DIR`), which was enabled on development
  splits only. `scripts/eval_r2rce.sh` unsets it.
- **Settings were chosen on val_seen and `envdrop_dev`**, written to a manifest, and only
  then run on val_unseen.
- **val_unseen was evaluated four times with inference changes**: `single` (first
  manifest), its two ablations (`horizon`, and deferral without the horizon change), and
  `best` (second manifest). All four are in the table above; there are no unreported
  runs. `best` was designed after the `single` result on val_unseen was known, using
  development data only. It is therefore a second use of that split, and quoting the
  maximum of the table carries a small selection bias. `single` is the first, fully
  independent result.
- **The second-opinion checkpoint was selected on 200 val_unseen episodes** when it was
  trained. In `best` it only votes on STOP. On the 1,639 val_unseen episodes outside
  that subset, `baseline` scores 58.94 SR / 50.84 SPL and `best` 60.59 / 49.41, the same
  gain as on the complete split.
- **Backtracking uses low-level control**, not teleporting, in every reported number.
- The number of GPUs changes episode batching and can flip a few episodes through
  floating-point differences in padding. The reported numbers use 8 GPUs × 2
  environments (4 GPUs for val_seen).

## 5. What did not help

Complete val_seen split, navigation checkpoint, `baseline` = 72.11 SR / 63.72 SPL.
C and D are two further checkpoints continued for 1,000 steps from the second-opinion
checkpoint (not released).

| Variant | SR | SPL | Comment |
| --- | ---: | ---: | --- |
| Action log-probability ensemble with the second checkpoint | 71.08 | 63.64 | about the mean of the members |
| Probability-average ensemble with the second checkpoint | 70.69 | 63.65 | |
| Four-checkpoint ensemble | 69.41 | 62.45 | −21 episodes net, p = 0.03 |
| Weight average of the two checkpoints | 70.69 | 62.60 | same as the ensemble |
| Weight average of four checkpoints | 69.41 | 61.82 | |
| Virtual 180° heading test-time augmentation | 70.57 | 63.59 | |
| No early STOP | 72.49 | 63.24 | SR unchanged, SPL lower |
| Deferral threshold 1.0, once / twice | 73.01 / 73.26 | 62.05 / 61.76 | larger SPL cost |
| Deferral twice with horizon 20 | 74.04 | 63.48 | two episodes more than once |
| Horizon 30 / 50 with deferral | 73.65 / 73.65 | 63.42 / 63.45 | 20 is enough |
| STOP node chosen by averaged STOP probabilities of four checkpoints | – | – | no node-level gain |

Also tested earlier on val_seen without gain: corrected GAH bearing, GAH weights 3e-6
and 3e-5, alternative GAH fusion rules, a GAH head fine-tuned further
(`pretrain/train_gah_only.py`), a periodic waypoint NMS, stronger occupancy penalties,
and a return-distance penalty for the STOP node.

Failure analysis on val_seen (`baseline`, 217 failures): 155 are confident STOP
decisions in the wrong place, and 173 never come within 3 m of the goal. Of the 44
failures that visited the goal region, 42 passed through it and stopped elsewhere with
high confidence, so a different rule for choosing the STOP node does not recover them.

## 6. Environment variables

| Variable | Effect |
| --- | --- |
| `ST_OCC_WAYPOINT`, `ST_OCC_DELTA` | occupancy mask on the waypoint heatmap and its penalty |
| `ST_OCC_EVAL_ONLY` | during training, enable the occupancy mask only in the validation process |
| `ST_GAH_WAYPOINT_MODE` | GAH fusion rule (`additive` in all reported runs) |
| `ST_GAH_CORRECT_POLAR`, `ST_GAH_PEAK_MODE` | corrected GAH bearing / peak selection (not used) |
| `ST_EARLY_STOP_MARGIN`, `ST_EARLY_STOP_MIN_STEPS` | early STOP margin and the first step it may apply |
| `ST_STOP_SCORE_MODE`, `ST_STOP_RETURN_PENALTY` | score used to choose the STOP node (`probability`, 0) |
| `ST_MAX_LOWLEVEL_STEPS` | budget of low-level actions enforced by the agent |
| `ST_STOP_VETO_MARGIN`, `ST_STOP_VETO_MAX` | self-margin STOP deferral and its count |
| `ST_ENSEMBLE_CKPTS`, `ST_ENSEMBLE_SHADOW` | extra checkpoints; with `SHADOW=1` they only give opinions |
| `ST_STOP_VETO_SHADOW_MARGIN`, `ST_STOP_VETO_VOTES` | deferral decided by the extra checkpoints |
| `ST_ENSEMBLE_WEIGHTS`, `ST_ENSEMBLE_MODE`, `ST_ROT_TTA_DEG` | action ensembling and heading augmentation (not used) |
| `ST_DIAG_DIR` | analysis-only per-step trace including ground-truth distance; development splits only |
| `ST_FIX_WAYPOINT_AUG`, `ST_CACHE_TEACHER_GEODESICS`, `ST_DDP_MANUAL_SYNC` | training options, see section 1 |
| `ST_EVAL_SPLIT`, `ST_EVAL_EVERY`, `ST_EVAL_EPISODES` | checkpoint selection during fine-tuning |
