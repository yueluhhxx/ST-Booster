"""Train ST-Booster on MLM, HSAP and GAHP, keeping only the best weights.

The checkpoint stores model and optimizer state; the online fine-tuner reads
its ``state_dict`` field.
Selection uses validation-unseen HSAP fused action accuracy, then fused loss,
then GAHP loss.  Validation samples and stochastic endpoints are repeatable.
"""

import json
import math
import os
import random
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import torch
import numpy as np


PRETRAIN_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PRETRAIN_ROOT / "pretrain_src"))

import train_r2r as upstream  # noqa: E402


_validation = {"split": None, "unseen_sap": None, "unseen_map": None}
_original_validate = upstream.validate
_original_validate_sap = upstream.validate_sap
_original_validate_map = upstream.validate_map
VALIDATION_SEED_BASE = 20261120


def track_validate(model, loaders, setname=""):
    # The upstream validation datasets sample a random endpoint.  Use the
    # same samples at each checkpoint, then restore training RNG exactly.
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    torch_rng = torch.get_rng_state()
    cuda_device = torch.cuda.current_device() if torch.cuda.is_available() else None
    cuda_rng = torch.cuda.get_rng_state(cuda_device) if cuda_device is not None else None
    rank = int(os.environ.get("RANK", "0"))
    split_offset = 0 if setname == "_seen" else 10000
    validation_seed = VALIDATION_SEED_BASE + split_offset + rank
    random.seed(validation_seed)
    np.random.seed(validation_seed)
    torch.random.default_generator.manual_seed(validation_seed)
    if cuda_device is not None:
        torch.cuda.manual_seed(validation_seed)

    _validation["split"] = setname
    if setname == "_unseen":
        _validation["unseen_sap"] = None
        _validation["unseen_map"] = None
    try:
        return _original_validate(model, loaders, setname=setname)
    finally:
        _validation["split"] = None
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.set_rng_state(torch_rng)
        if cuda_device is not None:
            torch.cuda.set_rng_state(cuda_rng, cuda_device)


def track_validate_sap(model, loader):
    metrics = _original_validate_sap(model, loader)
    if _validation["split"] == "_unseen":
        _validation["unseen_sap"] = metrics
    return metrics


def track_validate_map(model, loader):
    metrics = _original_validate_map(model, loader)
    if _validation["split"] == "_unseen":
        _validation["unseen_map"] = metrics
    return metrics


class BestOnlySaver:
    """Save one resumable checkpoint when unseen navigation validation improves."""

    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_path = self.output_dir / "best_model.pt"
        self.meta_path = self.output_dir / "best_meta.json"
        self.history_path = self.output_dir.parent / "logs" / "validation_history.jsonl"
        self.best_score = -math.inf
        self.best_loss = math.inf
        self.best_map_loss = math.inf
        if self.ckpt_path.is_file():
            # The checkpoint and sidecar JSON cannot be replaced as one
            # filesystem transaction.  Resolve an interrupted write using
            # the metrics embedded in the authoritative checkpoint.
            previous_ckpt = torch.load(self.ckpt_path, map_location='cpu')
            previous = previous_ckpt.get('selection')
            del previous_ckpt
            if previous is None:
                if not self.meta_path.is_file():
                    raise RuntimeError(f"Found {self.ckpt_path} without selection metadata")
                previous = json.loads(self.meta_path.read_text())
            self.best_score = float(previous["val_unseen_sap_facc"])
            self.best_loss = float(previous["val_unseen_sap_floss"])
            self.best_map_loss = float(previous["val_unseen_map_loss"])
        elif self.meta_path.exists():
            raise RuntimeError(f"Found {self.meta_path} without {self.ckpt_path}")

    @staticmethod
    def _to_cpu(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu()
        if isinstance(value, dict):
            return {key: BestOnlySaver._to_cpu(item) for key, item in value.items()}
        if isinstance(value, list):
            return [BestOnlySaver._to_cpu(item) for item in value]
        if isinstance(value, tuple):
            return tuple(BestOnlySaver._to_cpu(item) for item in value)
        return value

    @staticmethod
    def _save_atomically(obj, path):
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", prefix=f".{path.stem}.", suffix=".tmp",
                dir=str(path.parent), delete=False,
            ) as output:
                temp_path = Path(output.name)
                torch.save(obj, output)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temp_path, path)
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

    @staticmethod
    def _write_json_atomically(obj, path):
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", prefix=f".{path.stem}.",
                suffix=".tmp", dir=str(path.parent), delete=False,
            ) as output:
                temp_path = Path(output.name)
                json.dump(obj, output, indent=2, sort_keys=True)
                output.write("\n")
                output.flush()
                os.fsync(output.fileno())
            os.replace(temp_path, path)
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

    def save(self, model, step, optimizer=None):
        metrics = _validation["unseen_sap"]
        map_metrics = _validation["unseen_map"]
        if metrics is None or map_metrics is None:
            raise RuntimeError("Missing val_unseen HSAP or GAHP metrics before selection")

        score = float(metrics["facc"])
        loss = float(metrics["floss"])
        map_loss = float(map_metrics["loss"])
        if not all(math.isfinite(v) for v in (score, loss, map_loss)):
            raise RuntimeError(f"Non-finite val_unseen metrics: {metrics}, {map_metrics}")

        if os.environ.get("STBOOSTER_SMOKE") == "1":
            self.history_path.parent.mkdir(parents=True, exist_ok=True)
            with self.history_path.open("a", encoding="utf-8") as history:
                history.write(json.dumps({
                    "step": int(step),
                    "val_unseen_sap_facc": score,
                    "val_unseen_sap_floss": loss,
                    "val_unseen_map_loss": map_loss,
                    "smoke_mode": True,
                }, sort_keys=True) + "\n")
            upstream.LOGGER.info("Smoke validation at step %d: facc=%.6f", step, score)
            _validation["unseen_sap"] = None
            return

        improved = (score, -loss, -map_loss) > (
            self.best_score, -self.best_loss, -self.best_map_loss
        )
        entry = {
            "step": int(step),
            "val_unseen_sap_facc": score,
            "val_unseen_sap_floss": loss,
            "val_unseen_map_loss": map_loss,
            "best_updated": improved,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        if improved:
            state_dict = {
                (name[7:] if name.startswith("module.") else name):
                (tensor.detach().cpu() if isinstance(tensor, torch.Tensor) else tensor)
                for name, tensor in model.state_dict().items()
            }
            checkpoint = {
                'state_dict': state_dict,
                'optimizer': self._to_cpu(optimizer.state_dict()),
                'step': int(step),
                'selection': {
                    'val_unseen_sap_facc': score,
                    'val_unseen_sap_floss': loss,
                    'val_unseen_map_loss': map_loss,
                },
                'rank0_rng': {
                    'python': random.getstate(),
                    'numpy': np.random.get_state(),
                    'torch': torch.get_rng_state(),
                    'cuda': torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                },
            }
            self._save_atomically(checkpoint, self.ckpt_path)
            self._write_json_atomically({
                **entry,
                "checkpoint": str(self.ckpt_path),
                "selection_metric": "val_unseen HSAP fused accuracy; fused loss; GAHP MSE",
                "selection_seed_rank0": VALIDATION_SEED_BASE + 10000,
                "selection_seed_by_rank": "selection_seed_rank0 + RANK",
                "initialization": "LXMERT model_LXRT.pth",
                "optimizer_saved": True,
                "resume_note": "Resumes from the best validated step, not the last attempted step",
            }, self.meta_path)
            self.best_score = score
            self.best_loss = loss
            self.best_map_loss = map_loss
            upstream.LOGGER.info(
                "New best checkpoint at step %d: unseen SAP facc=%.6f, floss=%.6f",
                step, score, loss,
            )
        else:
            upstream.LOGGER.info(
                "Checkpoint unchanged at step %d: unseen SAP facc=%.6f, "
                "best=%.6f", step, score, self.best_score,
            )

        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        with self.history_path.open("a", encoding="utf-8") as history:
            history.write(json.dumps(entry, sort_keys=True) + "\n")
        _validation["unseen_sap"] = None
        _validation["unseen_map"] = None


def main():
    upstream.validate = track_validate
    upstream.validate_sap = track_validate_sap
    upstream.validate_map = track_validate_map
    upstream.ModelSaver = BestOnlySaver

    args = upstream.build_args()
    if "LOCAL_RANK" in os.environ:
        args.local_rank = int(os.environ["LOCAL_RANK"])
    if "WORLD_SIZE" in os.environ:
        args.world_size = int(os.environ["WORLD_SIZE"])
    if os.environ.get("STBOOSTER_SMOKE") == "1":
        if args.world_size not in (1, 8) or args.num_train_steps > 4:
            raise ValueError("Smoke mode requires one or eight GPUs and at most four steps")
        args.val_sample_num = 8
    else:
        if args.world_size != 8 or args.train_batch_size != 8:
            raise ValueError("Paper run requires 8 GPUs and batch size 8 per GPU")
        if args.num_train_steps != 200000 or args.gradient_accumulation_steps != 1:
            raise ValueError("Paper run requires 200,000 steps and accumulation 1")
        if set(args.train_datasets['R2R']['tasks']) != {'mlm', 'sap', 'map'}:
            raise ValueError("Paper run requires MLM, HSAP and GAHP tasks")
    # Upstream main() uses a module-level ``args`` inside its update loop.
    # Its original __main__ entry point creates that global before calling main().
    upstream.args = args
    upstream.main(args)


if __name__ == "__main__":
    main()
