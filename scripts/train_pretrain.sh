#!/usr/bin/env bash
# Offline pretraining of ST-Booster (MLM + hybrid single action prediction +
# guided attention heatmap prediction) from the LXMERT initialisation.
#
#   bash scripts/train_pretrain.sh [--gpus IDS] [--output DIR] [--resume] [--smoke]
#
# Reference setting: 8 GPUs x 8 examples (global batch 64), 200,000 steps,
# validation every 2,000 steps.  The checkpoint with the best val-unseen fused
# action accuracy (loss as tie breaker) is kept as <output>/ckpts/best_model.pt
# together with best_meta.json.  The released checkpoint was selected at step
# 114,000 (val-unseen fused action accuracy 0.780, GAH MSE 0.139).
#
# Needs the pretraining assets under data/pretrain/ (see README, section Data).
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON:-python}"

gpus=0,1,2,3,4,5,6,7
output="$repo/data/logs/pretrain/main"
batch_size=8
train_steps=200000
valid_steps=2000
port="${STBOOSTER_PRETRAIN_PORT:-16371}"
resume=0
smoke=0
while (($#)); do
  case "$1" in
    --gpus) gpus="$2"; shift 2 ;;
    --output) output="$2"; shift 2 ;;
    --port) port="$2"; shift 2 ;;
    --resume) resume=1; shift ;;
    --smoke) smoke=1; shift ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
if ((smoke)); then
  # Three optimiser steps on one GPU plus a tiny validation; no claim on accuracy.
  gpus="${gpus%%,*}"
  output="$repo/data/logs/pretrain/smoke"
  batch_size=1
  train_steps=3
  valid_steps=3
  export STBOOSTER_SMOKE=1
fi

assets="$repo/data/pretrain"
for name in CLIP-ViT-B-16-views-habitat.hdf5 ddppo_resnet50_depth_features.hdf5 \
            vit_b16_224_clip_patch_habitat.hdf5 depth_14x14.hdf5; do
  test -s "$assets/img_features/$name" || { echo "Missing feature file: $assets/img_features/$name" >&2; exit 2; }
done
for name in R2R_train_enc.jsonl R2R_prevalent_aug_train_enc.jsonl R2R_val_seen_enc.jsonl R2R_val_unseen_enc.jsonl; do
  test -s "$assets/datasets/R2R/annotations/pretrain_map/$name" || { echo "Missing annotation: $name" >&2; exit 2; }
done
for path in "$assets/datasets/R2R/annotations/scanvp_candview_relangles.json" \
            "$assets/datasets/R2R/connectivity/scans.txt" \
            "$assets/datasets/pretrained/LXMERT/model_LXRT.pth" \
            "$repo/bert_config/bert-base-uncased/vocab.txt"; do
  test -s "$path" || { echo "Missing input: $path" >&2; exit 2; }
done

resume_args=()
if ((resume)); then
  test -s "$output/ckpts/best_model.pt" || { echo "No best checkpoint to resume in $output" >&2; exit 2; }
  resume_args=(--checkpoint "$output/ckpts/best_model.pt")
fi

IFS=, read -r -a gpu_array <<< "$gpus"
nproc=${#gpu_array[@]}
mkdir -p "$output"
export CUDA_VISIBLE_DEVICES="$gpus"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
# Exact-value speed options used for the released checkpoint.
export STBOOSTER_REUSE_LAST_BEV="${STBOOSTER_REUSE_LAST_BEV:-1}"
export STBOOSTER_ASYNC_PREFETCH="${STBOOSTER_ASYNC_PREFETCH:-1}"
export PYTHONPATH="$repo/pretrain/pretrain_src${PYTHONPATH:+:$PYTHONPATH}"

cd "$repo/pretrain"
echo "gpus=$gpus batch/gpu=$batch_size steps=$train_steps output=$output smoke=$smoke"
exec "$python_bin" -m torch.distributed.run --nnodes=1 --nproc_per_node="$nproc" \
  --rdzv_backend=c10d --rdzv_endpoint="127.0.0.1:$port" --rdzv_id="stbooster_pretrain_$$" \
  train_best_only.py --world_size "$nproc" --vlnbert cmt \
  --model_config run_pt/r2r_model_config_dep.json \
  --config run_pt/r2r_pretrain_habitat.json \
  --train_batch_size "$batch_size" --val_batch_size "$batch_size" \
  --num_train_steps "$train_steps" --valid_steps "$valid_steps" \
  ${resume_args[@]+"${resume_args[@]}"} \
  --output_dir "$output"
