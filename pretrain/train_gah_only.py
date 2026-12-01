"""Fine-tune the ST-Booster GAH predictor on training trajectories only.

The online navigation checkpoint is never modified.  Selection uses a fixed
val_seen MAP MSE, and only one best GAH checkpoint is retained.
"""

import json
import math
import os
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch


PRETRAIN_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PRETRAIN_ROOT / "pretrain_src"))
import train_r2r as upstream  # noqa: E402
from optim import AdamW  # noqa: E402


os.environ["STBOOSTER_GAH_ONLY"] = "1"
_original_validate = upstream.validate
_original_validate_map = upstream.validate_map
_validation = {"split": None, "seen_map": None}
VALIDATION_SEED = 20261122


def strip_module_prefix(name):
    return name[7:] if name.startswith("module.") else name


def fixed_seen_validation(model, loaders, setname=""):
    if setname == "_unseen":
        # No target-split inspection or selection during this stage.
        return
    if setname != "_seen":
        raise ValueError("GAH selection requires val_seen")
    rng_python = random.getstate()
    rng_numpy = np.random.get_state()
    rng_torch = torch.get_rng_state()
    device = torch.cuda.current_device() if torch.cuda.is_available() else None
    rng_cuda = torch.cuda.get_rng_state(device) if device is not None else None
    rank = int(os.environ.get("RANK", "0"))
    random.seed(VALIDATION_SEED + rank)
    np.random.seed(VALIDATION_SEED + rank)
    torch.manual_seed(VALIDATION_SEED + rank)
    if device is not None:
        torch.cuda.manual_seed(VALIDATION_SEED + rank)
    _validation["split"] = setname
    _validation["seen_map"] = None
    try:
        return _original_validate(model, loaders, setname=setname)
    finally:
        _validation["split"] = None
        random.setstate(rng_python)
        np.random.set_state(rng_numpy)
        torch.set_rng_state(rng_torch)
        if device is not None:
            torch.cuda.set_rng_state(rng_cuda, device)


def capture_seen_map(model, loader):
    metrics = _original_validate_map(model, loader)
    if _validation["split"] == "_seen":
        _validation["seen_map"] = metrics
    return metrics


def build_gah_optimizer(model, opts):
    encoder_scale = float(os.environ.get("STBOOSTER_GAH_ENCODER_LR_SCALE", "0.1"))
    if not 0.0 < encoder_scale <= 1.0:
        raise ValueError("STBOOSTER_GAH_ENCODER_LR_SCALE must be in (0, 1]")
    no_decay = ("bias", "LayerNorm.bias", "LayerNorm.weight")
    grouped = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        is_head = strip_module_prefix(name).startswith("local_map_head.")
        scale = 1.0 if is_head else encoder_scale
        decay = 0.0 if any(part in name for part in no_decay) else opts.weight_decay
        grouped.setdefault((scale, decay), []).append(parameter)
    if not grouped:
        raise RuntimeError("No trainable GAH parameters")
    parameter_groups = [
        {"params": params, "weight_decay": decay, "lr_scale": scale}
        for (scale, decay), params in grouped.items()
    ]
    return AdamW(parameter_groups, lr=opts.learning_rate, betas=opts.betas)


class BestSeenMapSaver:
    def __init__(self, output_dir):
        self.directory = Path(output_dir)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.checkpoint = self.directory / "best_model.pt"
        self.metadata = self.directory / "best_meta.json"
        self.history = self.directory.parent / "logs" / "validation_history.jsonl"
        self.best_loss = math.inf
        if self.checkpoint.exists():
            if not self.metadata.exists():
                raise RuntimeError("GAH best checkpoint has no metadata")
            self.best_loss = float(json.loads(self.metadata.read_text())["val_seen_map_loss"])

    @staticmethod
    def to_cpu(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu()
        if isinstance(value, dict):
            return {key: BestSeenMapSaver.to_cpu(item) for key, item in value.items()}
        if isinstance(value, list):
            return [BestSeenMapSaver.to_cpu(item) for item in value]
        if isinstance(value, tuple):
            return tuple(BestSeenMapSaver.to_cpu(item) for item in value)
        return value

    @staticmethod
    def atomic_save(value, path):
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", prefix=".gah.", suffix=".tmp",
                dir=str(path.parent), delete=False,
            ) as handle:
                temporary = Path(handle.name)
                torch.save(value, handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()

    def save(self, model, step, optimizer=None):
        metrics = _validation["seen_map"]
        if metrics is None:
            raise RuntimeError("val_seen MAP MSE was not computed")
        loss = float(metrics["loss"])
        if not math.isfinite(loss):
            raise RuntimeError(f"Non-finite val_seen MAP MSE at step {step}: {loss}")
        improved = loss < self.best_loss
        self.history.parent.mkdir(parents=True, exist_ok=True)
        with self.history.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "step": int(step), "val_seen_map_loss": loss,
                "best_updated": improved,
            }, sort_keys=True) + "\n")
        if improved:
            state_dict = {
                strip_module_prefix(name): tensor.detach().cpu()
                for name, tensor in model.state_dict().items()
            }
            checkpoint = {
                "stage": "gah_finetune",
                "state_dict": state_dict,
                "optimizer": self.to_cpu(optimizer.state_dict()),
                "step": int(step),
                "selection": {"val_seen_map_loss": loss},
                "parent_checkpoint": os.environ["STBOOSTER_GAH_PARENT_CKPT"],
                "train_mode": os.environ["STBOOSTER_GAH_TRAIN_MODE"],
                "encoder_lr_scale": float(os.environ["STBOOSTER_GAH_ENCODER_LR_SCALE"]),
            }
            self.atomic_save(checkpoint, self.checkpoint)
            meta_tmp = self.metadata.with_suffix(".json.tmp")
            meta_tmp.write_text(json.dumps({
                "stage": "gah_finetune",
                "step": int(step),
                "val_seen_map_loss": loss,
                "checkpoint": str(self.checkpoint),
                "parent_checkpoint": checkpoint["parent_checkpoint"],
                "selection_split": "val_seen",
                "validation_seed_base": VALIDATION_SEED,
                "train_mode": checkpoint["train_mode"],
                "encoder_lr_scale": checkpoint["encoder_lr_scale"],
            }, indent=2) + "\n")
            os.replace(meta_tmp, self.metadata)
            self.best_loss = loss
            upstream.LOGGER.info(
                "New GAH best at step %d: val_seen MAP MSE %.6f", step, loss
            )
        else:
            upstream.LOGGER.info(
                "GAH checkpoint unchanged at step %d: MAP MSE %.6f, best %.6f",
                step, loss, self.best_loss,
            )
        _validation["seen_map"] = None


def main():
    train_mode = os.environ.get("STBOOSTER_GAH_TRAIN_MODE", "head")
    if train_mode not in ("head", "encoder"):
        raise ValueError("STBOOSTER_GAH_TRAIN_MODE must be head or encoder")
    os.environ["STBOOSTER_GAH_TRAIN_MODE"] = train_mode
    os.environ.setdefault("STBOOSTER_GAH_ENCODER_LR_SCALE", "0.1")
    args = upstream.build_args()
    if not args.checkpoint:
        raise ValueError("GAH fine-tuning requires a pretrained checkpoint")
    if "LOCAL_RANK" in os.environ:
        args.local_rank = int(os.environ["LOCAL_RANK"])
    if "WORLD_SIZE" in os.environ:
        args.world_size = int(os.environ["WORLD_SIZE"])
    args.train_datasets["R2R"]["tasks"] = ["map"]
    args.train_datasets["R2R"]["mix_ratio"] = [1]
    # Upstream constructs a second validation database unconditionally.
    # Point it at val_seen too, and skip its unused validation pass above.
    args.train_datasets["R2R"]["val_unseen_traj_files"] = list(
        args.train_datasets["R2R"]["val_seen_traj_files"]
    )
    args.val_sample_num = 8 if os.environ.get("STBOOSTER_GAH_SMOKE") == "1" else None
    if args.num_train_steps < 1 or args.valid_steps < 1:
        raise ValueError("Training and validation step counts must be positive")
    if args.world_size < 1 or args.world_size > 8:
        raise ValueError("Expected one to eight GPUs")
    best_path = Path(args.output_dir) / "ckpts" / "best_model.pt"
    resuming = os.environ.get("STBOOSTER_GAH_RESUME") == "1"
    if best_path.exists() and not resuming:
        raise RuntimeError(f"GAH output already has a best checkpoint: {best_path}")
    if resuming and Path(args.checkpoint).resolve() != best_path.resolve():
        raise ValueError("Resume checkpoint must equal this stage's best_model.pt")
    if resuming and train_mode != json.loads(
        (best_path.parent / "best_meta.json").read_text()
    )["train_mode"]:
        raise ValueError("Resume train mode differs from saved GAH stage")
    os.environ.setdefault(
        "STBOOSTER_GAH_PARENT_CKPT",
        str(Path(args.checkpoint).resolve()) if not resuming
        else json.loads((best_path.parent / "best_meta.json").read_text())["parent_checkpoint"],
    )
    upstream.validate = fixed_seen_validation
    upstream.validate_map = capture_seen_map
    upstream.build_optimizer = build_gah_optimizer
    upstream.ModelSaver = BestSeenMapSaver
    upstream.args = args  # The upstream loop reads this module global.
    upstream.main(args)


if __name__ == "__main__":
    main()
