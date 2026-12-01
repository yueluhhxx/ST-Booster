#!/usr/bin/env python3
"""Remove optimiser / RNG state from a training checkpoint for release.

Usage:
  python tools/strip_checkpoint.py nav      data/logs/checkpoints/EXP/best.pth  checkpoints/my_nav.pth
  python tools/strip_checkpoint.py pretrain data/logs/pretrain/main/ckpts/best_model.pt checkpoints/my_pretrain.pt

``nav`` keeps ``state_dict`` and ``iteration``.  ``pretrain`` keeps
``state_dict``, ``step`` and the validation ``selection`` record that the
navigation model checks before loading pretraining weights.
"""
import sys

import torch


def main():
    if len(sys.argv) != 4 or sys.argv[1] not in ("nav", "pretrain"):
        raise SystemExit(__doc__)
    kind, source, target = sys.argv[1:]
    checkpoint = torch.load(source, map_location="cpu")
    if kind == "nav":
        stripped = {"state_dict": checkpoint["state_dict"], "iteration": int(checkpoint["iteration"])}
    else:
        stripped = {key: checkpoint[key] for key in ("state_dict", "step", "selection") if key in checkpoint}
        if "selection" not in stripped:
            raise SystemExit("pretraining checkpoint has no validation selection record")
    torch.save(stripped, target)
    print("wrote {} ({} tensors)".format(target, len(stripped["state_dict"])))


if __name__ == "__main__":
    main()
