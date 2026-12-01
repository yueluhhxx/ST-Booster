#!/usr/bin/env bash
# Online fine-tuning of the ST-Booster navigation policy on R2R-CE.
#
#   bash scripts/train_finetune.sh [--recipe gah_occ|plain] [--gpus IDS] [--exp-name NAME]
#                                  [--select-split val_seen|val_unseen] [--smoke] [--resume]
#
# Recipes
#   gah_occ  (default) the recipe of the released navigation checkpoint:
#            GAH + depth occupancy in the training loop, corrected front-sector
#            waypoint augmentation, teleport backtracking while training,
#            teacher-forcing decay every 2,000 steps, 20,000 steps.
#   plain    the recipe of the released second-opinion checkpoint: policy trained
#            without GAH (GAH only at validation), original waypoint augmentation,
#            low-level control backtracking, decay every 3,000 steps.
#
# Every 2,000 steps the candidate is validated on a fixed, scene-balanced subset
# of 200 episodes of --select-split with low-level control, and only the best
# checkpoint is kept in data/logs/checkpoints/<exp-name>/best.pth.
# The reference setting is 8 GPUs x 2 environments (global batch 16); about
# 40-60 hours on 8 A100 GPUs.  With fewer GPUs the global batch changes.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON:-python}"

recipe=gah_occ
gpus=0,1,2,3,4,5,6,7
experiment=
select_split=val_seen
port=16413
smoke=0
resume=0
pretrain_ckpt="$repo/checkpoints/stbooster_pretrain.pt"
while (($#)); do
  case "$1" in
    --recipe) recipe="$2"; shift 2 ;;
    --gpus) gpus="$2"; shift 2 ;;
    --exp-name) experiment="$2"; shift 2 ;;
    --select-split) select_split="$2"; shift 2 ;;
    --pretrain-ckpt) pretrain_ckpt="$2"; shift 2 ;;
    --port) port="$2"; shift 2 ;;
    --smoke) smoke=1; shift ;;
    --resume) resume=1; shift ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ "$recipe" == gah_occ || "$recipe" == plain ]] || { echo "--recipe must be gah_occ or plain" >&2; exit 2; }
[[ "$select_split" == val_seen || "$select_split" == val_unseen ]] || { echo "bad --select-split" >&2; exit 2; }
experiment="${experiment:-stbooster_finetune_${recipe}}"

for path in "$pretrain_ckpt" \
    "$repo/data/datasets/R2R_VLNCE_v1-2_preprocessed_BERTidx/train/train_bertidx.json.gz" \
    "$repo/data/datasets/R2R_VLNCE_v1-2_preprocessed_BERTidx/$select_split/${select_split}_bertidx.json.gz" \
    "$repo/data/scene_datasets/mp3d" \
    "$repo/data/wp_pred/check_cwp_bestdist_hfov90" \
    "$repo/data/ddppo-models/gibson-2plus-resnet50.pth" \
    "$repo/bert_config/bert-base-uncased/config.json"; do
  test -e "$path" || { echo "Missing input: $path (see README, section Data)" >&2; exit 2; }
done

IFS=, read -r -a gpu_array <<< "$gpus"
nproc=${#gpu_array[@]}
logical_ids='['
for ((rank=0; rank<nproc; rank++)); do
  ((rank > 0)) && logical_ids+=','
  logical_ids+="$rank"
done
logical_ids+=']'

checkpoint_dir="$repo/data/logs/checkpoints/$experiment"
resume_opts=(IL.load_from_ckpt False IL.is_requeue False)
if ((resume)); then
  test -s "$checkpoint_dir/best.pth" || { echo "Nothing to resume in $checkpoint_dir" >&2; exit 2; }
  resume_opts=(IL.load_from_ckpt True IL.is_requeue False IL.ckpt_to_load "$checkpoint_dir/best.pth")
elif [[ -e "$checkpoint_dir/best.pth" ]]; then
  echo "Experiment already has a best checkpoint; use --resume or another --exp-name: $checkpoint_dir" >&2
  exit 2
fi

export CUDA_VISIBLE_DEVICES="$gpus"
export ST_DDP_MANUAL_SYNC=1                       # average gradients once per rollout
export ST_EVAL_SPLIT="$select_split" ST_EVAL_EVERY=2000 ST_EVAL_EPISODES=200
export ST_GAH_WAYPOINT_MODE=additive
export ST_EARLY_STOP_MARGIN=-0.3 ST_EARLY_STOP_MIN_STEPS=3
export ST_STOP_SCORE_MODE=probability ST_STOP_RETURN_PENALTY=0 ST_MOTION_RESELECT=0
export ST_OCC_DELTA=0.0001
unset ST_DIAG_DIR ST_GAH_AGREEMENT_MIN ST_GAH_CORRECT_POLAR ST_GAH_PEAK_MODE
unset ST_EARLY_STOP_PEAK ST_EARLY_STOP_PATIENCE ST_EARLY_STOP_DROP
unset ST_ENSEMBLE_CKPTS ST_ENSEMBLE_SHADOW ST_STOP_VETO_MARGIN ST_STOP_VETO_VOTES
unset ST_STOP_VETO_SHADOW_MARGIN ST_MAX_LOWLEVEL_STEPS ST_ROT_TTA_DEG
case "$recipe" in
  gah_occ)
    export ST_FIX_WAYPOINT_AUG=1 ST_CACHE_TEACHER_GEODESICS=1
    export ST_OCC_WAYPOINT=1 ST_OCC_EVAL_ONLY=0
    recipe_opts=(IL.back_algo teleport IL.decay_interval 2000 IL.sample_ratio 0.75
                 IL.waypoint_aug True MODEL.USE_GAH True MODEL.GAH_WEIGHT 0.00001) ;;
  plain)
    # Validation uses GAH only (no occupancy mask, no early STOP), as when the
    # released second-opinion checkpoint was selected.
    unset ST_FIX_WAYPOINT_AUG ST_CACHE_TEACHER_GEODESICS
    unset ST_OCC_EVAL_ONLY ST_OCC_DELTA ST_EARLY_STOP_MARGIN ST_EARLY_STOP_MIN_STEPS
    export ST_OCC_WAYPOINT=0
    recipe_opts=(IL.back_algo control IL.decay_interval 3000 IL.sample_ratio 0.75
                 IL.waypoint_aug True MODEL.USE_GAH False MODEL.GAH_WEIGHT 0.00001) ;;
esac
size_opts=(NUM_ENVIRONMENTS 2 IL.batch_size 2 IL.iters 20000)
if ((smoke)); then
  # Two optimiser steps and a two-episode validation; proves the code path only.
  export ST_EVAL_EVERY=2 ST_EVAL_EPISODES=2
  size_opts=(NUM_ENVIRONMENTS 1 IL.batch_size 1 IL.iters 2 IL.log_every 1 IL.max_traj_len 3)
fi
export GLOG_minloglevel=2 MAGNUM_LOG=quiet TF_CPP_MIN_LOG_LEVEL=2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"

cd "$repo"
mkdir -p data/logs
echo "recipe=$recipe gpus=$gpus experiment=$experiment select_split=$select_split smoke=$smoke"
exec "$python_bin" -m torch.distributed.run --nnodes=1 --nproc_per_node="$nproc" \
  --rdzv_backend=c10d --rdzv_endpoint="127.0.0.1:$port" --rdzv_id="$experiment" \
  run.py --exp_name "$experiment" --run-type train \
  --exp-config run_r2r/stbooster_r2rce.yaml \
  SIMULATOR_GPU_IDS "$logical_ids" TORCH_GPU_IDS "$logical_ids" GPU_NUMBERS "$nproc" \
  "${size_opts[@]}" "${recipe_opts[@]}" \
  MODEL.pretrained_path "$pretrain_ckpt" MODEL.value_pretrained_path "$pretrain_ckpt" \
  "${resume_opts[@]}"
