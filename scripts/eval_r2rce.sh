#!/usr/bin/env bash
# Evaluate ST-Booster on R2R-CE.
#
#   bash scripts/eval_r2rce.sh [--mode MODE] [--split SPLIT] [--gpus IDS] [options]
#
# Modes (val_unseen SR / SPL measured with the released checkpoints, 8 GPUs):
#   best      second-opinion STOP deferral + horizon 20 + 500-action budget   60.63 / 49.09
#   single    self-margin STOP deferral + horizon 20 + 500-action budget      60.09 / 49.73
#   horizon   horizon 20 + 500-action budget                                  59.54 / 50.64
#   baseline  15 planning steps, no deferral                                  59.11 / 50.57
# Every mode uses GAH (weight 1e-5), the depth occupancy mask (delta 1e-4),
# the early STOP margin -0.3 and low-level control for backtracking.
#
# The policy never receives goal positions, reference paths or metrics.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON:-python}"

mode=best
split=val_unseen
gpus=0
port=16389
num_envs=2
episode_count=-1
experiment=
nav_ckpt="$repo/checkpoints/stbooster_r2rce_nav.pth"
second_ckpt="$repo/checkpoints/stbooster_r2rce_second_opinion.pth"
pretrain_ckpt="$repo/checkpoints/stbooster_pretrain.pt"
extra_opts=()
while (($#)); do
  case "$1" in
    --mode) mode="$2"; shift 2 ;;
    --split) split="$2"; shift 2 ;;
    --gpus) gpus="$2"; shift 2 ;;
    --port) port="$2"; shift 2 ;;
    --num-envs) num_envs="$2"; shift 2 ;;
    --episode-count) episode_count="$2"; shift 2 ;;
    --exp-name) experiment="$2"; shift 2 ;;
    --nav-ckpt) nav_ckpt="$2"; shift 2 ;;
    --second-opinion-ckpt) second_ckpt="$2"; shift 2 ;;
    --pretrain-ckpt) pretrain_ckpt="$2"; shift 2 ;;
    --opt) extra_opts+=("$2" "$3"); shift 3 ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ "$split" == val_unseen || "$split" == val_seen ]] || { echo "--split must be val_unseen or val_seen" >&2; exit 2; }
experiment="${experiment:-stbooster_eval_${mode}_${split}}"

IFS=, read -r -a gpu_array <<< "$gpus"
nproc=${#gpu_array[@]}
logical_ids='['
for ((rank=0; rank<nproc; rank++)); do
  ((rank > 0)) && logical_ids+=','
  logical_ids+="$rank"
done
logical_ids+=']'
if [[ "$episode_count" != -1 ]]; then
  ((episode_count % nproc == 0)) || { echo "--episode-count must be divisible by the number of GPUs" >&2; exit 2; }
  episode_count=$((episode_count / nproc))
fi

for path in "$nav_ckpt" "$pretrain_ckpt" \
    "$repo/data/wp_pred/check_cwp_bestdist_hfov90" \
    "$repo/data/ddppo-models/gibson-2plus-resnet50.pth" \
    "$repo/bert_config/bert-base-uncased/config.json" \
    "$repo/data/datasets/R2R_VLNCE_v1-2_preprocessed_BERTidx/$split/${split}_bertidx.json.gz"; do
  test -e "$path" || { echo "Missing input: $path (see README, section Data)" >&2; exit 2; }
done
results="$repo/data/logs/eval_results/$experiment"
test ! -e "$results" || { echo "Result directory exists, choose another --exp-name: $results" >&2; exit 2; }

# Inference settings shared by every mode.
export ST_GAH_WAYPOINT_MODE=additive ST_GAH_CORRECT_POLAR=0 ST_GAH_PEAK_MODE=legacy
export ST_OCC_WAYPOINT=1 ST_OCC_DELTA=0.0001
export ST_EARLY_STOP_MARGIN=-0.3 ST_EARLY_STOP_MIN_STEPS=3
export ST_STOP_SCORE_MODE=probability ST_STOP_RETURN_PENALTY=0 ST_MOTION_RESELECT=0
unset ST_DIAG_DIR ST_OCC_EVAL_ONLY ST_GAH_AGREEMENT_MIN
unset ST_ENSEMBLE_CKPTS ST_ENSEMBLE_SHADOW ST_ENSEMBLE_WEIGHTS ST_ENSEMBLE_MODE ST_ROT_TTA_DEG
unset ST_STOP_VETO_MARGIN ST_STOP_VETO_VOTES ST_STOP_VETO_SHADOW_MARGIN ST_STOP_VETO_MAX
unset ST_MAX_LOWLEVEL_STEPS
case "$mode" in
  best)
    test -e "$second_ckpt" || { echo "Missing second-opinion checkpoint: $second_ckpt" >&2; exit 2; }
    export ST_ENSEMBLE_CKPTS="$second_ckpt" ST_ENSEMBLE_SHADOW=1
    export ST_STOP_VETO_SHADOW_MARGIN=0.5 ST_STOP_VETO_MAX=1 ST_MAX_LOWLEVEL_STEPS=500
    extra_opts+=(IL.max_traj_len 20) ;;
  single)
    export ST_STOP_VETO_MARGIN=0.5 ST_STOP_VETO_MAX=1 ST_MAX_LOWLEVEL_STEPS=500
    extra_opts+=(IL.max_traj_len 20) ;;
  horizon)
    export ST_MAX_LOWLEVEL_STEPS=500
    extra_opts+=(IL.max_traj_len 20) ;;
  baseline) ;;
  *) echo "--mode must be best, single, horizon or baseline" >&2; exit 2 ;;
esac

export CUDA_VISIBLE_DEVICES="$gpus"
export GLOG_minloglevel=2 MAGNUM_LOG=quiet TF_CPP_MIN_LOG_LEVEL=2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"

cd "$repo"
mkdir -p data/logs
log="data/logs/${experiment}.log"
echo "mode=$mode split=$split gpus=$gpus experiment=$experiment (log: $log)"
"$python_bin" -m torch.distributed.run --nnodes=1 --nproc_per_node="$nproc" \
  --rdzv_backend=c10d --rdzv_endpoint="127.0.0.1:$port" --rdzv_id="$experiment" \
  run.py --exp_name "$experiment" --run-type eval \
  --exp-config run_r2r/stbooster_r2rce.yaml \
  SIMULATOR_GPU_IDS "$logical_ids" TORCH_GPU_IDS "$logical_ids" GPU_NUMBERS "$nproc" \
  NUM_ENVIRONMENTS "$num_envs" VIDEO_OPTION '[]' \
  EVAL.USE_CKPT_CONFIG False EVAL.SPLIT "$split" EVAL.EPISODE_COUNT "$episode_count" \
  EVAL.CKPT_PATH_DIR "$nav_ckpt" IL.back_algo control \
  MODEL.USE_GAH True MODEL.GAH_WEIGHT 0.00001 \
  MODEL.pretrained_path "$pretrain_ckpt" MODEL.value_pretrained_path "$pretrain_ckpt" \
  ${extra_opts[@]+"${extra_opts[@]}"} > "$log" 2>&1

"$python_bin" tools/summarize_eval.py "$results"
