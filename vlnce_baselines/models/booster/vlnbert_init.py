"""Initialize the online MGAF model with the matching pretraining backbone.

The public ST-Booster checkout accidentally imports a missing ``models.bev``
module. Its online architecture is ``booster.vilmodel_cmt`` and shares encoder
parameter names with the pretraining ``GlocalTextPathCMT``.
"""

import os
import torch
from transformers import PretrainedConfig


def get_vlnbert_models(config=None):
    from vlnce_baselines.models.booster.vilmodel_cmt import GlocalTextPathNavCMT

    if config is None:
        raise ValueError("A model config is required")
    cfg_name = (
        "bert_config/bert-base-uncased"
        if config.task_type == "r2r"
        else "bert_config/xlm-roberta-base"
    )
    vis_config = PretrainedConfig.from_pretrained(cfg_name)
    if config.task_type == "rxr":
        vis_config.type_vocab_size = 2
    vis_config.max_action_steps = 100
    vis_config.image_feat_size = 512
    vis_config.use_depth_embedding = config.use_depth_embedding
    vis_config.depth_feat_size = 128
    vis_config.angle_feat_size = 4
    vis_config.num_l_layers = 9
    vis_config.num_pano_layers = 2
    vis_config.num_x_layers = 4
    vis_config.graph_sprels = config.use_sprels
    vis_config.glocal_fuse = "dynamic"
    vis_config.fix_lang_embedding = config.fix_lang_embedding
    vis_config.fix_pano_embedding = config.fix_pano_embedding
    vis_config.update_lang_bert = not vis_config.fix_lang_embedding
    vis_config.output_attentions = True
    vis_config.pred_head_dropout_prob = 0.1
    vis_config.use_lang2visn_attn = True
    vis_config.bev_dim = config.MAP_DIM
    vis_config.bev_res = config.MAP_RES

    model = GlocalTextPathNavCMT(vis_config)
    checkpoint_path = config.pretrained_path
    if checkpoint_path is None:
        raise ValueError("MODEL.pretrained_path must be the new ST-Booster pretraining best checkpoint")
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    smoke_legacy = os.environ.get("ST_ALLOW_INCOMPATIBLE_SMOKE") == "1"
    if not smoke_legacy:
        selection = checkpoint.get("selection", {}) if isinstance(checkpoint, dict) else {}
        gah_stage = isinstance(checkpoint, dict) and checkpoint.get("stage") == "gah_finetune"
        valid_gah = (
            gah_stage
            and "val_seen_map_loss" in selection
            and isinstance(checkpoint.get("parent_checkpoint"), str)
        )
        valid_pretrain = {"val_unseen_sap_facc", "val_unseen_map_loss"}.issubset(selection)
        if not (valid_gah or valid_pretrain):
            raise RuntimeError(
                "Expected a validated ST-Booster pretraining or GAH-only "
                "checkpoint with its stage selection metrics"
            )
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Unexpected pretraining checkpoint format: {checkpoint_path}")

    target = model.state_dict()
    matched = {}
    mismatched = []
    for key, value in checkpoint.items():
        if key.startswith("module."):
            key = key[len("module."):]
        if key.startswith("bert."):
            key = key[len("bert."):]
        if key in target:
            if target[key].shape == value.shape:
                matched[key] = value
            else:
                mismatched.append((key, tuple(value.shape), tuple(target[key].shape)))

    # A failed transfer must stop the paper run instead of silently starting
    # from random weights. The old BEVBert checkpoint is allowed only for an
    # explicitly marked smoke test and never by the formal runner.
    for prefix in ("embeddings.", "lang_encoder.", "img_embeddings.",
                   "local_encoder.", "global_encoder."):
        keys = [key for key in target if key.startswith(prefix)]
        total = sum(target[key].numel() for key in keys)
        loaded = sum(target[key].numel() for key in keys if key in matched)
        required_fraction = 0.80 if smoke_legacy else 1.0
        if not total or loaded / total < required_fraction:
            raise RuntimeError(
                f"Pretraining load covers only {loaded}/{total} parameters in {prefix}; "
                f"mismatched examples: {mismatched[:5]}"
            )
    for prefix in ("sap_bevfuse_linear.", "local_map_head.",
                   "local_sap_head.", "global_sap_head.", "sap_fuse_linear."):
        keys = [key for key in target if key.startswith(prefix)]
        loaded = sum(key in matched for key in keys)
        print(f"Pretraining transfer {prefix}: {loaded}/{len(keys)} tensors", flush=True)
        if not smoke_legacy and (not keys or loaded != len(keys)):
            raise RuntimeError(f"Missing pretraining weights for {prefix} in {checkpoint_path}")
    model.load_state_dict(matched, strict=False)
    print(
        f"Loaded ST-Booster pretraining checkpoint {checkpoint_path}: "
        f"{len(matched)}/{len(target)} matching model tensors, "
        f"{len(mismatched)} shape mismatches",
        flush=True,
    )
    return model
