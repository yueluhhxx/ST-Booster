#!/usr/bin/env python3
"""Build the 3,000-episode ``envdrop_dev`` development split.

The split is a fixed random sample (seed 20261201) of the VLN-CE EnvDrop
episodes: training scenes with speaker-generated instructions that the
navigation policy was not fine-tuned on.  It was used, together with val_seen,
to choose inference settings without touching val_unseen.

Usage (from the repository root):
  python tools/build_envdrop_dev.py [--count 3000] [--seed 20261201]

Reads   data/datasets/R2R_VLNCE_v1-2_preprocessed/envdrop/envdrop{,_gt}.json.gz
Writes  data/dev_splits/envdrop_dev/envdrop_dev_bertidx.json.gz
        data/dev_splits/envdrop_dev/envdrop_dev_gt.json.gz
The BERT tokenisation reproduces the released *_bertidx files exactly
(checked on all 778 val_seen and 10,819 train episodes).

Evaluate on it with:
  bash scripts/eval_r2rce.sh --mode best --split val_seen --exp-name NAME \
    --opt EVAL.SPLIT envdrop_dev \
    --opt TASK_CONFIG.DATASET.DATA_PATH 'data/dev_splits/{split}/{split}_bertidx.json.gz' \
    --opt TASK_CONFIG.TASK.NDTW.GT_PATH 'data/dev_splits/{split}/{split}_gt.json.gz' \
    --opt TASK_CONFIG.TASK.SDTW.GT_PATH 'data/dev_splits/{split}/{split}_gt.json.gz'
"""
import argparse
import gzip
import json
import os
import random

from transformers import BertTokenizer

DATA = "data/datasets"
MAX_LEN = 80


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--output", default="data/dev_splits/envdrop_dev")
    args = parser.parse_args()

    tokenizer = BertTokenizer(
        vocab_file=os.path.join(DATA, "R2R_VLNCE_v1-2_preprocessed_BERTidx/vocab.txt"),
        do_lower_case=True,
    )

    def encode(text):
        ids = tokenizer.encode(text, add_special_tokens=True)
        if len(ids) > MAX_LEN:
            ids = ids[: MAX_LEN - 1] + [102]
        return ids + [0] * (MAX_LEN - len(ids))

    with gzip.open(os.path.join(
            DATA, "R2R_VLNCE_v1-2_preprocessed_BERTidx/val_seen/val_seen_bertidx.json.gz"), "rt") as handle:
        reference = json.load(handle)
    mismatches = sum(
        encode(e["instruction"]["instruction_text"]) != e["instruction"]["instruction_tokens"]
        for e in reference["episodes"]
    )
    if mismatches:
        raise SystemExit("tokenisation differs from the released val_seen file on {} episodes".format(mismatches))

    with gzip.open(os.path.join(DATA, "R2R_VLNCE_v1-2_preprocessed/envdrop/envdrop.json.gz"), "rt") as handle:
        episodes = json.load(handle)["episodes"]
    with gzip.open(os.path.join(DATA, "R2R_VLNCE_v1-2_preprocessed/envdrop/envdrop_gt.json.gz"), "rt") as handle:
        ground_truth = json.load(handle)

    rng = random.Random(args.seed)
    chosen = rng.sample(sorted(episodes, key=lambda e: e["episode_id"]), args.count)
    selected, selected_gt = [], {}
    for episode in chosen:
        episode = dict(episode)
        instruction = dict(episode["instruction"])
        instruction["instruction_tokens"] = encode(instruction["instruction_text"])
        episode["instruction"] = instruction
        selected.append(episode)
        selected_gt[str(episode["episode_id"])] = ground_truth[str(episode["episode_id"])]

    os.makedirs(args.output, exist_ok=True)
    name = os.path.basename(os.path.normpath(args.output))
    with gzip.open(os.path.join(args.output, name + "_bertidx.json.gz"), "wt") as handle:
        json.dump({"episodes": selected, "instruction_vocab": reference["instruction_vocab"]}, handle)
    with gzip.open(os.path.join(args.output, name + "_gt.json.gz"), "wt") as handle:
        json.dump(selected_gt, handle)
    print("wrote {} episodes to {}".format(len(selected), args.output))


if __name__ == "__main__":
    main()
