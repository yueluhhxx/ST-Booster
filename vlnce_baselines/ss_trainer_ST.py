import gc
import os
import sys
import subprocess
import glob
import datetime
import random
import warnings
from collections import defaultdict
from typing import Dict, List
import jsonlines
import seaborn as sns
import lmdb
import msgpack_numpy
import numpy as np
import math
import time
import torch
import torch.nn.functional as F
from torch.autograd import Variable
from torch.nn.parallel import DistributedDataParallel as DDP
import cv2
from copy import deepcopy
import tqdm
from gym import Space
from habitat import Config, logger
from habitat_baselines.common.baseline_registry import baseline_registry
from habitat_baselines.common.environments import get_env_class
from habitat_baselines.common.obs_transformers import (
    apply_obs_transforms_batch,
    apply_obs_transforms_obs_space,
    get_active_obs_transforms,
)
from scipy.ndimage import gaussian_filter
from habitat_baselines.common.tensorboard_utils import TensorboardWriter
from habitat_baselines.utils.common import batch_obs

from vlnce_baselines.common.aux_losses import AuxLosses
from vlnce_baselines.common.base_il_trainer import BaseVLNCETrainer
from vlnce_baselines.common.env_utils import construct_envs, construct_envs_for_rl, is_slurm_batch_job
from vlnce_baselines.common.utils import extract_instruction_tokens
from vlnce_baselines.common.motion_reselection import ranked_ghost_attempts, commit_attempts
from vlnce_baselines.common.manual_grad_sync import (
    ModuleForwardWrapper, average_gradients_after_backward,
)
from vlnce_baselines.common.teacher_geodesic_cache import RolloutGeodesicCache
from vlnce_baselines.common.stop_policy import (
    choose_stop_node, should_early_stop, stop_score,
)
from vlnce_baselines.models.graph_utils import GraphMap, MAX_DIST
from vlnce_baselines.utils import reduce_loss
import matplotlib.pyplot as plt
from .utils import get_camera_orientations12
from .utils import (
    length2mask, dir_angle_feature_with_ele,
)
from vlnce_baselines.common.utils import dis_to_con, gather_list_and_concat
from habitat_extensions.measures import NDTW, StepsTaken
from fastdtw import fastdtw

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=FutureWarning)
    import tensorflow as tf  # noqa: F401
import copy
import torch.distributed as distr
import gzip
import json
import cv2
from copy import deepcopy
from torch.cuda.amp import autocast, GradScaler
from vlnce_baselines.common.ops import pad_tensors_wgrad, gen_seq_masks
from torch.nn.utils.rnn import pad_sequence
from vlnce_baselines.models.st_utils import transfrom3D, bevpos_polar, PointCloud
from vlnce_baselines.models.graph_utils import heading_from_quaternion as my_heading_from_quaternion
from habitat_extensions.utils import generate_video, heading_from_quaternion
from vlnce_baselines.config.default import get_config

import re

# 定义提取方位词个数的函数
def count_direction_words(instruction):
    # 定义方位短语的正则表达式
    direction_phrases = [
        r"left",
        r"right",
        r"ahead",
        r"behind",
        r"before",
        r"through",
        r"down",
        r"up",
        r"outside",
        r"inside",
        r"pass",
        r"forward",
        r"back",
        r"middle",
        r"out",
        r"in",
        r"bottom",
        r"top",
        r"center",
        r"beyond",
        r"between",
        r"straight",
        r"close",
        r"near",
        r"nearby",
        r"along",
        r"opposite",
        r"under"
    ]
    
    # 将方位短语组合成一个正则表达式
    direction_pattern = r'\b(?:' + '|'.join(direction_phrases) + r')\b'
    
    # 使用re查找所有匹配
    matches = re.findall(direction_pattern, instruction)
    
    # 返回匹配的数量
    return len(matches)

def count_number_words(instruction):
    # 定义方位短语的正则表达式
    direction_phrases = [
        r"first",
        r"second",
        r"third",
        r"forth",
        r"one",
        r"two",
        r"three",
        r"four",
    ]
    
    # 将方位短语组合成一个正则表达式
    direction_pattern = r'\b(?:' + '|'.join(direction_phrases) + r')\b'
    
    # 使用re查找所有匹配
    matches = re.findall(direction_pattern, instruction)
    
    # 返回匹配的数量
    return len(matches)

def count_noun_words(instruction):
    # 定义方位短语的正则表达式
    direction_phrases = [
        r"wall",
        r"chair",
        r"door",
        r"table",
        r"picture", r"seating", r"board_panel", r"furniture", r"appliances", r"clothes", r"objects", r"misc", 
        r"cabinet", r"bathtub", r"counter", r"fireplace", r"lighting", r"beam", r"railing", r"shelving", r"blinds", r"gym_equipment",
        r"cushion", r"free-space", r"ceiling", r"toilet", r"stool", r"towel", r"mirror", r"tv_monitor", r"shower", r"column",
        r"window", r"structure", r"sofa", r"bed", r"curtain", r"other", r"chest_of_drawers", r"plant", r"sink", r"stairs",
    ]
    
    # 将方位短语组合成一个正则表达式
    direction_pattern = r'\b(?:' + '|'.join(direction_phrases) + r')\b'
    
    # 使用re查找所有匹配
    matches = re.findall(direction_pattern, instruction)
    
    # 返回匹配的数量
    return len(matches)

def count_instruction_length(instruction):
    # 直接返回指令的长度
    return len(instruction.split())

def _quat_with_heading_offset(ori, offset):
    """Yaw-only quaternion (x, y, z, w) whose heading is ``heading(ori) + offset``."""
    heading = my_heading_from_quaternion(ori) + offset
    return np.array([0.0, math.sin(heading / 2.0), 0.0, math.cos(heading / 2.0)])


def _path_cost_upper(start_pos, waypoint_positions, forward_step=0.25):
    """Upper bound on low-level actions needed to follow a planned path.

    Each leg costs at most 12 turn actions (180 degrees at 15 degrees per
    action) plus floor(distance / step) forward actions; two extra actions
    per leg absorb odometry drift between planned and executed positions.
    Only the agent's own map geometry is used.
    """
    cost = 0
    prev = np.asarray(start_pos, dtype=np.float64)
    for pos in waypoint_positions:
        pos = np.asarray(pos, dtype=np.float64)
        dist = float(np.linalg.norm(pos[[0, 2]] - prev[[0, 2]]))
        cost += 12 + int(dist // forward_step) + 2
        prev = pos
    return cost


def _combine_log_probs(log_probs, weights, mode):
    """Combine per-model action log-probabilities over one shared action set.

    ``logit`` is a weighted geometric mean (average of log-probabilities);
    ``prob`` is a weighted arithmetic mean of probabilities.  Structurally
    masked actions are ``-inf`` for every model and stay ``-inf``.
    """
    if len(log_probs) == 1:
        return log_probs[0]
    if mode == 'logit':
        combined = log_probs[0] * weights[0]
        for log_prob, weight in zip(log_probs[1:], weights[1:]):
            combined = combined + log_prob * weight
        return combined
    stacked = torch.stack([
        log_prob + math.log(weight) for log_prob, weight in zip(log_probs, weights)
    ])
    return torch.logsumexp(stacked, dim=0)


def pad_tensors(tensors, lens=None, pad=0):
    """B x [T, ...]"""
    if lens is None:
        lens = [t.size(0) for t in tensors]
    max_len = max(lens)
    bs = len(tensors)
    hid = list(tensors[0].size()[1:])
    size = [bs, max_len] + hid

    dtype = tensors[0].dtype
    device = tensors[0].device
    output = torch.zeros(*size, dtype=dtype).to(device)
    if pad:
        output.data.fill_(pad)
    for i, (t, l) in enumerate(zip(tensors, lens)):
        output.data[i, :l, ...] = t.data
    return output


@baseline_registry.register_trainer(name="SS-ST")
class RLTrainer(BaseVLNCETrainer):
    def __init__(self, config=None):
        super().__init__(config)
        self.max_len = int(config.IL.max_traj_len) #  * 0.97 transfered gt path got 0.96 spl

    def _make_dirs(self):
        if self.config.local_rank == 0:
            self._make_ckpt_dir()
            # os.makedirs(self.lmdb_features_dir, exist_ok=True)
            if self.config.EVAL.SAVE_RESULTS:
                self._make_results_dir()

    def get_ckpt_id(self, ckpt_path):
        match = re.search(r"iter(\d+)", os.path.basename(ckpt_path))
        return max(0, int(match.group(1)) // self.config.IL.log_every - 1) if match else 0

    def save_checkpoint(self, iteration: int):
        """Validate a transient candidate and retain only the best model.

        Validation is isolated in a second process so the live training policy,
        optimizer, and simulator state remain intact. The candidate is removed
        after comparison. The persistent checkpoint contains weights only.
        """
        validation_split = os.environ.get("ST_EVAL_SPLIT", "val_unseen").strip()
        if validation_split not in ("val_seen", "val_unseen"):
            raise ValueError("ST_EVAL_SPLIT must be val_seen or val_unseen")
        strategy_env_keys = (
            "ST_GAH_WAYPOINT_MODE", "ST_GAH_AGREEMENT_MIN",
            "ST_GAH_CORRECT_POLAR", "ST_GAH_PEAK_MODE",
            "ST_OCC_WAYPOINT", "ST_OCC_EVAL_ONLY", "ST_OCC_DELTA",
            "ST_STOP_SCORE_MODE", "ST_STOP_RETURN_PENALTY",
            "ST_EARLY_STOP_MARGIN", "ST_EARLY_STOP_MIN_STEPS",
            "ST_EARLY_STOP_PEAK", "ST_EARLY_STOP_PATIENCE",
            "ST_EARLY_STOP_DROP", "ST_MOTION_RESELECT",
        )
        selection_strategy = {
            "env": {key: os.environ.get(key) for key in strategy_env_keys},
            "gah_weight": float(self.config.MODEL.GAH_WEIGHT),
            "pretrained_path": self.config.MODEL.pretrained_path,
            "value_pretrained_path": self.config.MODEL.value_pretrained_path,
            "episodes": self.eval_episodes,
            "evaluation_back_algo": "control",
            "training_sync_mode": (
                "manual" if self.manual_gradient_sync else "ddp"
            ),
        }
        ckpt_dir = self.config.CHECKPOINT_FOLDER
        os.makedirs(ckpt_dir, exist_ok=True)
        candidate = os.path.join(ckpt_dir, f"ckpt.iter{iteration}.pth")
        best = os.path.join(ckpt_dir, "best.pth")
        meta_path = os.path.join(ckpt_dir, "best_meta.json")
        if os.path.isfile(meta_path):
            with open(meta_path) as handle:
                prior_meta = json.load(handle)
            prior_split = prior_meta.get("selection_split", "val_unseen")
            if prior_split != validation_split:
                raise ValueError(
                    f"Existing best checkpoint used {prior_split}; "
                    f"use a new experiment name for {validation_split}"
                )
            prior_strategy = prior_meta.get("selection_strategy")
            if prior_strategy is not None and prior_strategy != selection_strategy:
                raise ValueError(
                    "Existing best checkpoint used a different evaluation "
                    "strategy; use a new experiment name"
                )
            if prior_strategy is None and (
                any(value is not None for value in selection_strategy["env"].values())
                or selection_strategy["gah_weight"] != 1e-5
                or selection_strategy["episodes"] != prior_meta.get("episodes")
            ):
                raise ValueError(
                    "Existing best checkpoint predates strategy tracking; "
                    "use a new experiment name for this evaluation strategy"
                )
        torch.save({
            "state_dict": self.policy.state_dict(),
            "config": self.config,
            "iteration": iteration,
        }, candidate)

        eval_name = f"{os.path.basename(ckpt_dir)}_eval_{iteration}"
        eval_log_path = os.path.join(ckpt_dir, "validation.log")
        cmd = [
            sys.executable, "-u", "run.py", "--exp_name", eval_name,
            "--run-type", "eval", "--exp-config", "run_r2r/stbooster_r2rce.yaml",
            "SIMULATOR_GPU_IDS", "[0]", "TORCH_GPU_IDS", "[0]",
            "GPU_NUMBERS", "1", "NUM_ENVIRONMENTS", "1",
            "VIDEO_OPTION", "[]", "EVAL.EPISODE_COUNT", str(self.eval_episodes),
            "EVAL.SPLIT", validation_split,
            "IL.back_algo", "control",
            "EVAL.CKPT_PATH_DIR", candidate, "MODEL.USE_GAH", "True",
            "MODEL.GAH_WEIGHT", str(self.config.MODEL.GAH_WEIGHT),
            "MODEL.pretrained_path", self.config.MODEL.pretrained_path,
            "MODEL.value_pretrained_path", self.config.MODEL.value_pretrained_path,
        ]
        with open(eval_log_path, "a") as log_file:
            log_file.write(f"\nVALIDATING STEP {iteration}: {' '.join(cmd)}\n")
            log_file.flush()
            eval_env = None
            if os.environ.get("ST_OCC_EVAL_ONLY", "0") == "1":
                # Keep the extra depth renders out of online training while
                # enabling the same observation-only mask during validation.
                eval_env = os.environ.copy()
                eval_env["ST_OCC_WAYPOINT"] = "1"
            result = subprocess.run(cmd, stdout=log_file, stderr=subprocess.STDOUT,
                                    cwd=os.getcwd(), check=False, env=eval_env)
        if result.returncode != 0:
            os.unlink(candidate)
            raise RuntimeError(f"Validation failed at step {iteration}; see {eval_log_path}")

        results_dir = os.path.join(self.config.RESULTS_DIR.rsplit(os.sep, 1)[0], eval_name)
        stats = glob.glob(os.path.join(results_dir, f"stats_ckpt_*_{validation_split}.json"))
        if len(stats) != 1:
            os.unlink(candidate)
            raise RuntimeError(f"Expected one {validation_split} metrics file in {results_dir}, got {stats}")
        with open(stats[0]) as handle:
            metrics = json.load(handle)
        score = (float(metrics["success"]), float(metrics["spl"]))
        if os.path.isfile(meta_path):
            with open(meta_path) as handle:
                prior = json.load(handle)
            best_score = (float(prior["success"]), float(prior["spl"]))
        else:
            best_score = (-1.0, -1.0)

        if score > best_score:
            # The validation candidate stays light; only a selected best
            # carries optimizer and AMP state for interruption recovery.
            best_tmp = best + ".tmp"
            torch.save({
                "state_dict": self.policy.state_dict(),
                "config": self.config,
                "optim_state": self.optimizer.state_dict(),
                "scaler_state": self.scaler.state_dict(),
                "iteration": iteration,
            }, best_tmp)
            os.replace(best_tmp, best)
            os.unlink(candidate)
            meta = {"iteration": iteration, "success": score[0],
                    "spl": score[1], "episodes": self.eval_episodes,
                    "selection_split": validation_split,
                    "selection_strategy": selection_strategy,
                    "checkpoint": best, "metrics": metrics}
            tmp_meta = meta_path + ".tmp"
            with open(tmp_meta, "w") as handle:
                json.dump(meta, handle, indent=2)
            os.replace(tmp_meta, meta_path)
            logger.info(f"New best checkpoint at {iteration}: SR={score[0]:.4f}, SPL={score[1]:.4f}")
        else:
            os.unlink(candidate)
            logger.info(f"Checkpoint unchanged at {iteration}: SR={score[0]:.4f}, SPL={score[1]:.4f}")

    def _set_config(self):
        self.split = self.config.TASK_CONFIG.DATASET.SPLIT
        self.config.defrost()
        self.config.defrost() 
        self.config.TASK_CONFIG.TASK.NDTW.SPLIT = self.split
        self.config.TASK_CONFIG.TASK.SDTW.SPLIT = self.split
        self.config.TASK_CONFIG.ENVIRONMENT.ITERATOR_OPTIONS.MAX_SCENE_REPEAT_STEPS = -1
        self.config.SIMULATOR_GPU_IDS = self.config.SIMULATOR_GPU_IDS[self.config.local_rank]
        self.config.use_pbar = not is_slurm_batch_job()
        ''' if choosing image '''
        resize_config = self.config.RL.POLICY.OBS_TRANSFORMS.RESIZER_PER_SENSOR.SIZES
        crop_config = self.config.RL.POLICY.OBS_TRANSFORMS.CENTER_CROPPER_PER_SENSOR.SENSOR_CROPS
        task_config = self.config.TASK_CONFIG
        camera_orientations = get_camera_orientations12()
        for sensor_type in ["RGB", "DEPTH"]:
            resizer_size = dict(resize_config)[sensor_type.lower()]
            cropper_size = dict(crop_config)[sensor_type.lower()]
            sensor = getattr(task_config.SIMULATOR, f"{sensor_type}_SENSOR")
            for action, orient in camera_orientations.items():
                camera_template = f"{sensor_type}_{action}"
                camera_config = deepcopy(sensor)
                camera_config.ORIENTATION = camera_orientations[action]
                camera_config.UUID = camera_template.lower()
                setattr(task_config.SIMULATOR, camera_template, camera_config)
                task_config.SIMULATOR.AGENT_0.SENSORS.append(camera_template)
                resize_config.append((camera_template.lower(), resizer_size))
                crop_config.append((camera_template.lower(), cropper_size))
        self.config.RL.POLICY.OBS_TRANSFORMS.RESIZER_PER_SENSOR.SIZES = resize_config
        self.config.RL.POLICY.OBS_TRANSFORMS.CENTER_CROPPER_PER_SENSOR.SENSOR_CROPS = crop_config
        self.config.TASK_CONFIG = task_config
        self.config.SENSORS = task_config.SIMULATOR.AGENT_0.SENSORS
        if self.config.VIDEO_OPTION:
            self.config.TASK_CONFIG.TASK.MEASUREMENTS.append("TOP_DOWN_MAP_VLNCE")
            self.config.TASK_CONFIG.TASK.MEASUREMENTS.append("DISTANCE_TO_GOAL")
            self.config.TASK_CONFIG.TASK.MEASUREMENTS.append("SUCCESS")
            self.config.TASK_CONFIG.TASK.MEASUREMENTS.append("SPL")
            os.makedirs(self.config.VIDEO_DIR, exist_ok=True)
            shift = 0.
            orient_dict = {
                'Back': [0, math.pi + shift, 0],            # Back
                'Down': [-math.pi / 2, 0 + shift, 0],       # Down
                'Front':[0, 0 + shift, 0],                  # Front
                'Right':[0, math.pi / 2 + shift, 0],        # Right
                'Left': [0, 3 / 2 * math.pi + shift, 0],    # Left
                'Up':   [math.pi / 2, 0 + shift, 0],        # Up
            }
            sensor_uuids = []
            H = 224
            for sensor_type in ["RGB"]:
                sensor = getattr(self.config.TASK_CONFIG.SIMULATOR, f"{sensor_type}_SENSOR")
                for camera_id, orient in orient_dict.items():
                    camera_template = f"{sensor_type}{camera_id}"
                    camera_config = deepcopy(sensor)
                    camera_config.WIDTH = H
                    camera_config.HEIGHT = H
                    camera_config.ORIENTATION = orient
                    camera_config.UUID = camera_template.lower()
                    camera_config.HFOV = 90
                    sensor_uuids.append(camera_config.UUID)
                    setattr(self.config.TASK_CONFIG.SIMULATOR, camera_template, camera_config)
                    self.config.TASK_CONFIG.SIMULATOR.AGENT_0.SENSORS.append(camera_template)
        self.config.freeze()

        self.world_size = self.config.GPU_NUMBERS
        self.local_rank = self.config.local_rank
        self.batch_size = self.config.IL.batch_size
        torch.cuda.set_device(self.device)
        if self.world_size > 1:
            distr.init_process_group(backend='nccl', init_method='env://',
                                     timeout=datetime.timedelta(hours=6))
            self.device = self.config.TORCH_GPU_IDS[self.local_rank]
            self.config.defrost()
            self.config.TORCH_GPU_ID = self.config.TORCH_GPU_IDS[self.local_rank]
            self.config.freeze()
            torch.cuda.set_device(self.device)

    def _init_envs(self):
        # for DDP to load different data
        self.config.defrost()
        self.config.TASK_CONFIG.SEED = self.config.TASK_CONFIG.SEED + self.local_rank
        self.config.freeze()

        self.envs = construct_envs(
            self.config, 
            get_env_class(self.config.ENV_NAME),
            auto_reset_done=False
        )
        env_num = self.envs.num_envs
        dataset_len = sum(self.envs.number_of_episodes)
        logger.info(f'LOCAL RANK: {self.local_rank}, ENV NUM: {env_num}, DATASET LEN: {dataset_len}')
        observation_space = self.envs.observation_spaces[0]
        action_space = self.envs.action_spaces[0]
        self.obs_transforms = get_active_obs_transforms(self.config)
        observation_space = apply_obs_transforms_obs_space(
            observation_space, self.obs_transforms
        )

        return observation_space, action_space

    def choose_mode(self):
        if random.random() < self.random_ratio:
            return 'random'
        else:
            return 'waypoint'

    def _build_projector(self):
        self.bev_dim = self.config.MODEL.MAP_DIM
        self.bev_res = self.config.MODEL.MAP_RES
        logger.info(f"Map_dim and Map_res: {self.bev_dim, self.bev_res}")
        self.bev_detail_dim = 5
        #self.bev_detail_res = 0.25
        self.bev_detail_res = self.bev_res/self.bev_detail_dim
        self.projector = PointCloud(math.radians(90),
                                    1,
                                    feature_map_height=14,
                                    feature_map_width=14,
                                    map_dim=self.bev_dim,
                                    map_res=self.bev_res,
                                    world_shift_origin=torch.FloatTensor([0,0,0]).to(self.device),
                                    z_clip_threshold=0.5,
                                    device=self.device)

        self.bev_pos = bevpos_polar(self.bev_dim).to(self.device)
        self.bev_pos = self.bev_pos[None,:,:,:] # 1 x 11 x 11 x 3

    def _initialize_policy(
        self,
        config: Config,
        load_from_ckpt: bool,
        observation_space: Space,
        action_space: Space,
    ):
        start_iter = 0
        policy = baseline_registry.get_policy(self.config.MODEL.policy_name)
        self.policy = policy.from_config(
            config=config,
            observation_space=observation_space,
            action_space=action_space,
        )
        ''' initialize the waypoint predictor here '''
        from vlnce_baselines.waypoint_pred.TRM_net import BinaryDistPredictor_TRM
        self.waypoint_predictor = BinaryDistPredictor_TRM(device=self.device)
        cwp_fn = 'data/wp_pred/check_cwp_bestdist_hfov63' if self.config.MODEL.task_type == 'rxr' else 'data/wp_pred/check_cwp_bestdist_hfov90'
        self.waypoint_predictor.load_state_dict(torch.load(cwp_fn, map_location = torch.device('cpu'))['predictor']['state_dict'])
        for param in self.waypoint_predictor.parameters():
            param.requires_grad_(False)

        self.policy.to(self.device)
        self.waypoint_predictor.to(self.device)
        self.num_recurrent_layers = self.policy.net.num_recurrent_layers
        self._build_projector()

        self.manual_gradient_sync = (
            self.config.GPU_NUMBERS > 1
            and os.environ.get('ST_DDP_MANUAL_SYNC', '0') == '1'
        )
        if self.config.GPU_NUMBERS > 1:
            print('Using', self.config.GPU_NUMBERS,'GPU!')
            if self.manual_gradient_sync:
                # The network is called in several modes and for a variable
                # number of steps before a single backward.  Synchronizing
                # gradients once afterwards avoids DDP's repeated-ready hook
                # while retaining net.module.* checkpoint keys.
                self.policy.net = ModuleForwardWrapper(self.policy.net.to(self.device))
            else:
                static_graph = os.environ.get('ST_DDP_STATIC_GRAPH', '0') == '1'
                self.policy.net = DDP(self.policy.net.to(self.device), device_ids=[self.device],
                    output_device=self.device,
                    find_unused_parameters=not static_graph,
                    static_graph=static_graph,
                    broadcast_buffers=False)
        self.optimizer = torch.optim.AdamW(self.policy.parameters(), lr=self.config.IL.lr)
        self.use_GAH = self.config.MODEL.USE_GAH
        self.GAH_weight = self.config.MODEL.GAH_WEIGHT
        self.use_noise = self.config.MODEL.USE_NOISE
        self.use_global_noise = self.config.MODEL.USE_GLOBAL_NOISE
        self.global_random_noise = self.config.MODEL.GLOBAL_RANDOM_NOISE
        self.random_noise = self.config.MODEL.RANDOM_NOISE
        self.random_ratio = getattr(self.config, "RANDOM_RATIO", 0.0)
        if self.use_GAH:
            from vlnce_baselines.models.GAH_model import Valuemap
            value_pretrained_path = self.config.MODEL.value_pretrained_path
            value_config = get_config('run_r2r/value_map.yaml')
            value_config.defrost()
            value_config.MODEL.pretrained_path = value_pretrained_path
            value_config.MODEL.MAP_DIM = self.config.MODEL.MAP_DIM
            value_config.MODEL.MAP_RES = self.config.MODEL.MAP_RES
            value_config.freeze()

            valuemap_predictor = baseline_registry.get_policy(value_config.MODEL.policy_name)
            self.valuemap_predictor = valuemap_predictor.from_config(
                config=value_config,
                observation_space=observation_space,
                action_space=action_space,
            )
            #self.valuemap_predictor = copy.deepcopy(self.policy)
            self.valuemap_predictor.to(self.device)
            for param in self.valuemap_predictor.parameters():
                param.requires_grad_(False)
            self.valuemap_predictor.eval()
            logger.info(f"Loaded VALUE_MAP pre-teained weights from checkpoint: {value_config.MODEL.pretrained_path}")
            logger.info(f"VALUE_MAP weight: {self.GAH_weight}")
            logger.info(f"VALUE_MAP size: {value_config.MODEL.MAP_DIM, value_config.MODEL.MAP_RES}")
        if load_from_ckpt:
            if config.IL.is_requeue:
                import glob
                ckpt_list = list(filter(os.path.isfile, glob.glob(config.CHECKPOINT_FOLDER + "/*")) )
                ckpt_list.sort(key=os.path.getmtime)
                ckpt_path = ckpt_list[-1]
            else:
                ckpt_path = config.IL.ckpt_to_load
            ckpt_dict = self.load_checkpoint(ckpt_path, map_location="cpu")
            start_iter = ckpt_dict["iteration"]

            if 'module' in list(ckpt_dict['state_dict'].keys())[0] and self.config.GPU_NUMBERS == 1:
                self.policy.net = torch.nn.DataParallel(self.policy.net.to(self.device),
                    device_ids=[self.device], output_device=self.device)
                self.policy.load_state_dict(ckpt_dict["state_dict"], strict=False)
                self.policy.net = self.policy.net.module
                self.waypoint_predictor = torch.nn.DataParallel(self.waypoint_predictor.to(self.device),
                    device_ids=[self.device], output_device=self.device)
            else:
                self.policy.load_state_dict(ckpt_dict["state_dict"], strict=False)
            if config.IL.load_from_ckpt and "optim_state" in ckpt_dict:
                self.optimizer.load_state_dict(ckpt_dict["optim_state"])
                self.resume_scaler_state = ckpt_dict.get("scaler_state")
            logger.info(f"Loaded weights from checkpoint: {ckpt_path}, iteration: {start_iter}")

        # ---- evaluation-time ensemble (eval/infer only) -------------------
        # Extra navigation checkpoints share the frozen RGB/depth encoders and
        # the waypoint candidates with the primary policy; only their
        # ``vln_bert`` weights differ.  Each member keeps its own topological
        # map embeddings and contributes action log-probabilities.
        self.ens_policies = []
        self.ens_names = []
        ens_text = os.environ.get('ST_ENSEMBLE_CKPTS', '').strip()
        if load_from_ckpt and ens_text:
            primary_state = self.policy.state_dict()
            for member_path in [p for p in ens_text.split(',') if p.strip()]:
                member_path = member_path.strip()
                member = policy.from_config(
                    config=config,
                    observation_space=observation_space,
                    action_space=action_space,
                )
                member_state = torch.load(member_path, map_location='cpu')['state_dict']
                member_state = {
                    (k.replace('net.module.', 'net.', 1) if k.startswith('net.module.') else k): v
                    for k, v in member_state.items()
                }
                for key, value in member_state.items():
                    if '.rgb_encoder.' in key or '.depth_encoder.' in key:
                        ref_key = key.replace('net.', 'net.module.', 1)
                        ref = primary_state.get(ref_key, primary_state.get(key))
                        if ref is None or not torch.equal(ref.cpu(), value):
                            raise RuntimeError(
                                'Ensemble member has a different frozen encoder: '
                                f'{member_path} {key}'
                            )
                missing, unexpected = member.load_state_dict(member_state, strict=False)
                if missing or unexpected:
                    raise RuntimeError(
                        f'Ensemble member key mismatch for {member_path}: '
                        f'missing={missing[:5]} unexpected={unexpected[:5]}'
                    )
                member.net.rgb_encoder = None
                member.net.depth_encoder = None
                member.to(self.device)
                member.eval()
                for param in member.parameters():
                    param.requires_grad_(False)
                self.ens_policies.append(member)
                self.ens_names.append(member_path)
                logger.info(f"Loaded ensemble member: {member_path}")
            del primary_state
        weight_text = os.environ.get('ST_ENSEMBLE_WEIGHTS', '').strip()
        if weight_text:
            self.ens_weights = [float(x) for x in weight_text.split(',')]
        else:
            self.ens_weights = [1.0] * (1 + len(self.ens_policies))
        if len(self.ens_weights) != 1 + len(self.ens_policies) or any(
            (not math.isfinite(w)) or w <= 0 for w in self.ens_weights
        ):
            raise ValueError('ST_ENSEMBLE_WEIGHTS needs one positive weight per model (primary first)')
        total_weight = sum(self.ens_weights)
        self.ens_weights = [w / total_weight for w in self.ens_weights]
        self.ens_mode = os.environ.get('ST_ENSEMBLE_MODE', 'logit').strip()
        if self.ens_mode not in ('logit', 'prob'):
            raise ValueError('ST_ENSEMBLE_MODE must be logit or prob')
        # Virtual-heading test-time augmentation: the same observation and
        # graph are re-expressed in ego frames rotated by these offsets.
        tta_text = os.environ.get('ST_ROT_TTA_DEG', '').strip()
        self.tta_offsets = [math.radians(float(x)) for x in tta_text.split(',') if x.strip()] if tta_text else []
        self.tta_offsets = [x for x in self.tta_offsets if abs(x) > 1e-9] + [0.0]
        logger.info(
            f"Eval ensemble: members={len(self.ens_policies)} weights={self.ens_weights} "
            f"mode={self.ens_mode} tta_offsets_deg={[round(math.degrees(x), 1) for x in self.tta_offsets]}"
        )

        params = sum(param.numel() for param in self.policy.parameters())
        params_t = sum(
            p.numel() for p in self.policy.parameters() if p.requires_grad
        )
        
        logger.info(f"Agent parameters: {params/1e6:.2f} MB. Trainable: {params_t/1e6:.2f} MB.")
        logger.info("Finished setting up policy.")

        return start_iter

    def _teacher_action(self, batch_angles, batch_distances, candidate_lengths):
        if self.config.MODEL.task_type == 'r2r':
            cand_dists_to_goal = [[] for _ in range(len(batch_angles))]
            oracle_cand_idx = []
            for j in range(len(batch_angles)):
                for k in range(len(batch_angles[j])):
                    angle_k = batch_angles[j][k]
                    forward_k = batch_distances[j][k]
                    dist_k = self.envs.call_at(j, "cand_dist_to_goal", {"angle": angle_k, "forward": forward_k})
                    cand_dists_to_goal[j].append(dist_k)
                curr_dist_to_goal = self.envs.call_at(j, "current_dist_to_goal")
                # if within target range (which def as 3.0)
                if curr_dist_to_goal < 1.5:
                    oracle_cand_idx.append(candidate_lengths[j] - 1)
                else:
                    oracle_cand_idx.append(np.argmin(cand_dists_to_goal[j]))
            return oracle_cand_idx
        elif self.config.MODEL.task_type == 'rxr':
            kargs = []
            current_episodes = self.envs.current_episodes()
            for i in range(self.envs.num_envs):
                kargs.append({
                    'ref_path':self.gt_data[str(current_episodes[i].episode_id)]['locations'],
                    'angles':batch_angles[i],
                    'distances':batch_distances[i],
                    'candidate_length':candidate_lengths[i]
                })
            oracle_cand_idx = self.envs.call(["get_cand_idx"]*self.envs.num_envs, kargs)
            return oracle_cand_idx

    def _teacher_action_new(self, batch_gmap_vp_ids, batch_no_vp_left):
        teacher_actions = []
        cur_episodes = self.envs.current_episodes()
        for i, (gmap_vp_ids, gmap, no_vp_left) in enumerate(zip(batch_gmap_vp_ids, self.gmaps, batch_no_vp_left)):
            curr_dis_to_goal = self.envs.call_at(i, "current_dist_to_goal")
            if curr_dis_to_goal < 1.5:
                teacher_actions.append(0)
            else:
                if no_vp_left:
                    teacher_actions.append(-100)
                elif self.config.IL.expert_policy == 'spl':
                    ghost_vp_pos = [(vp, random.choice(pos)) for vp, pos in gmap.ghost_real_pos.items()]
                    teacher_cache = getattr(self, "_teacher_geodesic_cache", None)
                    if teacher_cache is None:
                        ghost_dis_to_goal = [
                            self.envs.call_at(i, "point_dist_to_goal", {"pos": p[1]})
                            for p in ghost_vp_pos
                        ]
                    else:
                        ghost_dis_to_goal = teacher_cache.distances(
                            i, (p[1] for p in ghost_vp_pos),
                            lambda position: self.envs.call_at(
                                i, "point_dist_to_goal", {"pos": position}
                            ),
                        )
                    target_ghost_vp = ghost_vp_pos[np.argmin(ghost_dis_to_goal)][0]
                    teacher_actions.append(gmap_vp_ids.index(target_ghost_vp))
                elif self.config.IL.expert_policy == 'ndtw':
                    ghost_vp_pos = [(vp, random.choice(pos)) for vp, pos in gmap.ghost_real_pos.items()]
                    target_ghost_vp = self.envs.call_at(i, "ghost_dist_to_ref", {
                        "ghost_vp_pos": ghost_vp_pos,
                        "ref_path": self.gt_data[str(cur_episodes[i].episode_id)]['locations'],
                    })
                    teacher_actions.append(gmap_vp_ids.index(target_ghost_vp))
                else:
                    raise NotImplementedError
       
        return torch.tensor(teacher_actions).cuda()

    def _vp_feature_variable(self, obs):
        batch_rgb_fts, batch_dep_fts, batch_loc_fts = [], [], []
        batch_nav_types, batch_view_lens = [], []

        for i in range(self.envs.num_envs):
            rgb_fts, dep_fts, loc_fts , nav_types = [], [], [], []
            cand_idxes = np.zeros(12, dtype=np.bool_)
            cand_idxes[obs['cand_img_idxes'][i]] = True
            # cand
            rgb_fts.append(obs['cand_rgb'][i])
            dep_fts.append(obs['cand_depth'][i])
            loc_fts.append(obs['cand_angle_fts'][i])
            nav_types += [1] * len(obs['cand_angles'][i])
            # non-cand
            rgb_fts.append(obs['pano_rgb'][i][~cand_idxes])
            dep_fts.append(obs['pano_depth'][i][~cand_idxes])
            loc_fts.append(obs['pano_angle_fts'][~cand_idxes])
            nav_types += [0] * (12-np.sum(cand_idxes))
            
            batch_rgb_fts.append(torch.cat(rgb_fts, dim=0))
            batch_dep_fts.append(torch.cat(dep_fts, dim=0))
            batch_loc_fts.append(torch.cat(loc_fts, dim=0))
            batch_nav_types.append(torch.LongTensor(nav_types))
            batch_view_lens.append(len(nav_types))
        # collate
        batch_rgb_fts = pad_tensors_wgrad(batch_rgb_fts)
        batch_dep_fts = pad_tensors_wgrad(batch_dep_fts)
        batch_loc_fts = pad_tensors_wgrad(batch_loc_fts).cuda()
        batch_nav_types = pad_sequence(batch_nav_types, batch_first=True).cuda()
        batch_view_lens = torch.LongTensor(batch_view_lens).cuda()

        return {
            'rgb_fts': batch_rgb_fts, 
            'dep_fts': batch_dep_fts, 
            'loc_fts': batch_loc_fts,
            'nav_types': batch_nav_types, 
            'view_lens': batch_view_lens,
        }

    def lift(self, cur_pos, cur_ori, rgb_grid, depth_grid):
        '''  unproject rgbs and depths to pointcloud in world coord '''
        bs = self.envs.num_envs
        num_view = 12

        xyzhe = np.zeros([bs, num_view, 5])
        for i, (pos_i, ori_i) in enumerate(zip(cur_pos, cur_ori)):
            x, y, z = pos_i
            xyzhe[i, :, 0] = x
            xyzhe[i, :, 1] = y
            xyzhe[i, :, 2] = z
            xyzhe[i, :, 3] = -np.arange(12) * np.radians(30) + my_heading_from_quaternion(ori_i)
            xyzhe[i, :, 4] = np.pi
        T = transfrom3D(xyzhe.reshape(-1,5))
        T = torch.from_numpy(T).cuda()  # bs, NUM_VIEW, 4, 4

        depths = depth_grid.reshape(-1, 1, 14, 14).cuda() * 10
        pc, pc_mask = self.projector.forward(depths, T)
        pc = pc.reshape(bs, -1, 3)
        pc_mask = pc_mask.reshape(bs, -1)
        
        rgbs = rgb_grid.reshape(-1, 14, 14, 768).cuda()
        pc_feat = rgbs.reshape(bs, -1, 768)

        return pc, pc_mask, pc_feat
        # return pc.cpu(), pc_mask.cpu(), pc_feat.cpu()
    
    def splat(self, cur_pos, cur_ori, pc, pc_mask, pc_feat):
        '''
            1. transform pointcloud to ego coord
            2. project to bev
        '''
        bs = self.envs.num_envs

        S = []
        for i, pos_i in enumerate(cur_pos):
            x, y, z = pos_i
            S.append([np.array([x, y, z])])
        S = np.vstack(S).astype(np.float32)              # bs, 3
        S = torch.from_numpy(S).cuda()
        xyzhe = np.zeros([bs, 5])
        for i, ori_i in enumerate(cur_ori):
            xyzhe[i, 3] = -my_heading_from_quaternion(ori_i)
        T = torch.from_numpy(transfrom3D(xyzhe)).cuda()  # bs, 4, 4

        # transform to ego coord
        pc = pc - S[:, None, :]
        ones = torch.ones(pc.shape[:2]).unsqueeze(-1).cuda()
        pc1 = torch.cat([pc, ones], dim=-1)               # bs, N, 4
        pc1 = torch.matmul(pc1, T.transpose(1, 2))        # bs, N, 4
        pc = pc1[:, :, :3]                                # bs, N, 3

        # project to bev
        # viz = False
        bev_fts, bev_masks = self.projector.project_bev(pc, pc_mask, pc_feat)


        if not self.config.VIDEO_OPTION:
            bev_masks = torch.ones_like(bev_masks)
        bev_fts = bev_fts.reshape(bs, -1, 768)
        bev_masks = bev_masks.reshape(bs, -1)
        bev_pos_fts = self.bev_pos.expand(bs,-1,-1,-1).reshape(bs, -1, 3)

        return bev_fts, bev_masks, bev_pos_fts

    def _discretize_polar_relpos(self, cands_relpos):
        cx = cy = int((self.bev_dim-1) // 2)
        cands_x = cx + (cands_relpos[:,1] * np.sin(cands_relpos[:,0]) / self.bev_res).round()
        cands_y = cy - (cands_relpos[:,1] * np.cos(cands_relpos[:,0]) / self.bev_res).round()
        cands_xy = np.concatenate(
            [cands_x[:,None], cands_y[:,None]], axis=1
        )
        cands_xy[cands_xy<0] = 0
        cands_xy[cands_xy>=self.bev_dim] = self.bev_dim-1
        
        return cands_xy.astype(np.int64)

    def _discretize_detail_polar_relpos(self, cands_relpos):
        cx = cy = int((self.bev_dim*self.bev_detail_dim-1) // 2)
        cands_x = cx + (cands_relpos[:,1] * np.sin(cands_relpos[:,0]) / self.bev_detail_res).round()
        cands_y = cy - (cands_relpos[:,1] * np.cos(cands_relpos[:,0]) / self.bev_detail_res).round()
        cands_xy = np.concatenate(
            [cands_x[:,None], cands_y[:,None]], axis=1
        )
        cands_xy[cands_xy<0] = 0
        cands_xy[cands_xy>=self.bev_dim*self.bev_detail_dim] = self.bev_dim*self.bev_detail_dim-1
        
        return cands_xy.astype(np.int64)

    def _nav_bev_variable(self, cur_vp, cur_pos, cur_ori, gmaps):
        batch_pc = []
        batch_pc_mask = []
        batch_pc_feat = []

        batch_bev_nav_masks = []
        batch_bev_cand_vpids = []
        batch_bev_cand_idxs = []
        batch_bev_cand_detail_idxs = []
        batch_gmap_pos_fts = []
        batch_bev_path_idxs = []
        batch_node_num = []
        batch_bev_path_vpids = []

        for i, gmap in enumerate(gmaps):
            pc, pc_mask, pc_feat = gmap.gather_node_pc(cur_vp[i], order=1)
            batch_pc.append(pc)
            batch_pc_mask.append(pc_mask)
            batch_pc_feat.append(pc_feat)

            # map first-order candidate to bev, including cur_vp
            # cands_relpos: (ang, dis), clockwise
            cands_vp, cands_relpos, node_num  = gmap.get_neighbors(cur_vp[i], cur_pos[i], cur_ori[i])
            cands_idx_2d = self._discretize_polar_relpos(cands_relpos)
            cands_idx = cands_idx_2d[:,1] * self.bev_dim + cands_idx_2d[:,0]

            #cands_vp, cands_relpos, node_num  = gmap.get_neighbors(cur_vp[i], cur_pos[i], cur_ori[i])
            cands_detail_idx_2d = self._discretize_detail_polar_relpos(cands_relpos)
            cands_detail_idx = cands_detail_idx_2d[:,1] * self.bev_dim*self.bev_detail_dim + cands_detail_idx_2d[:,0]

            paths_vp, paths_relpos = gmap.get_path(cur_pos[i], cur_ori[i])
            paths_idx_2d = self._discretize_polar_relpos(paths_relpos)
            paths_idx = paths_idx_2d[:,1] * self.bev_dim + paths_idx_2d[:,0]

            bev_nav_masks = np.zeros(self.bev_dim * self.bev_dim).astype(np.bool_)
            bev_nav_masks[cands_idx] = True
            batch_bev_cand_vpids.append(cands_vp)
            batch_bev_nav_masks.append(torch.from_numpy(bev_nav_masks))
            batch_bev_cand_idxs.append(torch.from_numpy(cands_idx))
            batch_bev_cand_detail_idxs.append(torch.from_numpy(cands_detail_idx))
            batch_bev_path_idxs.append(paths_idx)
            batch_node_num.append(node_num)
            batch_bev_path_vpids.append(paths_vp)
            # global relative pos
            gmap_pos_fts = gmap.get_pos_fts(cur_vp[i], cur_pos[i], cur_ori[i], ['0'])   # '0' is the start node
            batch_gmap_pos_fts.append(torch.from_numpy(gmap_pos_fts))

        # collate
        batch_pc = pad_sequence(batch_pc, batch_first=True).cuda()
        batch_pc_mask = pad_sequence(batch_pc_mask, batch_first=True, padding_value=True).cuda()   # no depth mask
        batch_pc_feat = pad_sequence(batch_pc_feat, batch_first=True).cuda()
        batch_bev_nav_masks = pad_tensors(batch_bev_nav_masks).cuda()
        batch_bev_cand_idxs = pad_tensors(batch_bev_cand_idxs)
        batch_bev_cand_detail_idxs = pad_tensors(batch_bev_cand_detail_idxs)
        batch_gmap_pos_fts = pad_tensors(batch_gmap_pos_fts).expand(-1, self.bev_dim*self.bev_dim, -1).cuda()

        bev_fts, bev_masks, bev_pos_fts = self.splat(cur_pos, cur_ori, batch_pc, batch_pc_mask, batch_pc_feat)
        bev_pos_fts = torch.cat([batch_gmap_pos_fts, bev_pos_fts], dim=-1)
        if self.config.VIDEO_OPTION:
            bev_masks_vis = bev_masks[:,:,None].expand(-1,-1,3).int()*255
            bev_masks_vis[batch_bev_nav_masks] = torch.IntTensor([0,0,255]).cuda()
            bev_masks_vis = bev_masks_vis.cpu().numpy()
            bev_masks_vis = bev_masks_vis.reshape(self.envs.num_envs, self.bev_dim, self.bev_dim, 3)
            bev_masks_vis = [bev_masks_vis[i] for i in range(self.envs.num_envs)]
            bev_masks_vis = np.concatenate(bev_masks_vis, axis=1)
            cv2.imwrite('bev_masks.png', bev_masks_vis)

        return {
            'bev_fts': bev_fts, 
            'bev_pos_fts': bev_pos_fts,
            'bev_masks': bev_masks, 
            'bev_nav_masks': batch_bev_nav_masks,
            'bev_cand_idxs': batch_bev_cand_idxs, 
            'bev_cand_vpids': batch_bev_cand_vpids,
            'batch_bev_path_idxs': batch_bev_path_idxs,
            'batch_node_num': batch_node_num,
            'batch_bev_path_vpids': batch_bev_path_vpids,
            'batch_bev_cand_detail_idxs': batch_bev_cand_detail_idxs
        }
        
    def _nav_gmap_variable(self, cur_vp, cur_pos, cur_ori, gmaps):
        batch_gmap_vp_ids, batch_gmap_step_ids, batch_gmap_lens = [], [], []
        batch_gmap_img_fts, batch_gmap_pos_fts = [], []
        batch_gmap_pair_dists, batch_gmap_visited_masks = [], []
        batch_no_vp_left = []
        batch_gmap_vp = []

        for i, gmap in enumerate(gmaps):
            node_vp_ids = list(gmap.node_pos.keys())
            ghost_vp_ids = list(gmap.ghost_pos.keys())
            if len(ghost_vp_ids) == 0:
                batch_no_vp_left.append(True)
            else:
                batch_no_vp_left.append(False)

            gmap_vp_ids = [None] + node_vp_ids + ghost_vp_ids
            gmap_step_ids = [0] + [gmap.node_stepId[vp] for vp in node_vp_ids] + [0]*len(ghost_vp_ids)
            gmap_visited_masks = [0] + [1] * len(node_vp_ids) + [0] * len(ghost_vp_ids)
            gmap_vp = [None] + [vp for vp in node_vp_ids] + [vp for vp in ghost_vp_ids]

            gmap_img_fts = [gmap.get_node_embeds(vp) for vp in node_vp_ids] + \
                           [gmap.get_node_embeds(vp) for vp in ghost_vp_ids]
            gmap_img_fts = torch.stack(
                [torch.zeros_like(gmap_img_fts[0])] + gmap_img_fts, dim=0
            )

            gmap_pos_fts = gmap.get_pos_fts(
                cur_vp[i], cur_pos[i], cur_ori[i], gmap_vp_ids
            )
            gmap_pair_dists = np.zeros((len(gmap_vp_ids), len(gmap_vp_ids)), dtype=np.float32)
            for j in range(1, len(gmap_vp_ids)):
                for k in range(j+1, len(gmap_vp_ids)):
                    vp1 = gmap_vp_ids[j]
                    vp2 = gmap_vp_ids[k]
                    if not vp1.startswith('g') and not vp2.startswith('g'):
                        dist = gmap.shortest_dist[vp1][vp2]
                    elif not vp1.startswith('g') and vp2.startswith('g'):
                        front_dis2, front_vp2 = gmap.front_to_ghost_dist(vp2)
                        dist = gmap.shortest_dist[vp1][front_vp2] + front_dis2
                    elif vp1.startswith('g') and vp2.startswith('g'):
                        front_dis1, front_vp1 = gmap.front_to_ghost_dist(vp1)
                        front_dis2, front_vp2 = gmap.front_to_ghost_dist(vp2)
                        dist = front_dis1 + gmap.shortest_dist[front_vp1][front_vp2] + front_dis2
                    else:
                        raise NotImplementedError
                    gmap_pair_dists[j, k] = gmap_pair_dists[k, j] = dist / MAX_DIST
            
            batch_gmap_vp_ids.append(gmap_vp_ids)
            batch_gmap_step_ids.append(torch.LongTensor(gmap_step_ids))
            batch_gmap_lens.append(len(gmap_vp_ids))
            batch_gmap_img_fts.append(gmap_img_fts)
            batch_gmap_pos_fts.append(torch.from_numpy(gmap_pos_fts))
            batch_gmap_pair_dists.append(torch.from_numpy(gmap_pair_dists))
            batch_gmap_visited_masks.append(torch.BoolTensor(gmap_visited_masks))
            batch_gmap_vp.append(gmap_vp)
        
        # collate
        batch_gmap_step_ids = pad_sequence(batch_gmap_step_ids, batch_first=True).cuda()
        batch_gmap_img_fts = pad_tensors_wgrad(batch_gmap_img_fts)
        batch_gmap_pos_fts = pad_tensors_wgrad(batch_gmap_pos_fts).cuda()
        batch_gmap_lens = torch.LongTensor(batch_gmap_lens)
        batch_gmap_masks = gen_seq_masks(batch_gmap_lens).cuda()
        batch_gmap_visited_masks = pad_sequence(batch_gmap_visited_masks, batch_first=True).cuda()

        bs = self.envs.num_envs
        max_gmap_len = max(batch_gmap_lens)
        gmap_pair_dists = torch.zeros(bs, max_gmap_len, max_gmap_len).float()
        for i in range(bs):
            gmap_pair_dists[i, :batch_gmap_lens[i], :batch_gmap_lens[i]] = batch_gmap_pair_dists[i]
        gmap_pair_dists = gmap_pair_dists.cuda()

        return {
            'gmap_vp_ids': batch_gmap_vp_ids, 
            'gmap_step_ids': batch_gmap_step_ids,
            'gmap_img_fts': batch_gmap_img_fts, 
            'gmap_pos_fts': batch_gmap_pos_fts, 
            'gmap_masks': batch_gmap_masks, 
            'gmap_visited_masks': batch_gmap_visited_masks, 
            'gmap_pair_dists': gmap_pair_dists,
            'no_vp_left': batch_no_vp_left,
            'batch_gmap_vp': batch_gmap_vp
        }

    def _history_variable(self, obs):
        batch_size = obs['pano_rgb'].shape[0]
        hist_rgb_fts = obs['pano_rgb'][:, 0, ...].cuda()
        hist_pano_rgb_fts = obs['pano_rgb'].cuda()
        hist_pano_ang_fts = obs['pano_angle_fts'].unsqueeze(0).expand(batch_size, -1, -1).cuda()

        return hist_rgb_fts, hist_pano_rgb_fts, hist_pano_ang_fts

    @staticmethod
    def _pause_envs(envs, batch, envs_to_pause):
        if len(envs_to_pause) > 0:
            state_index = list(range(envs.num_envs))
            for idx in reversed(envs_to_pause):
                state_index.pop(idx)
                envs.pause_at(idx)
            
            for k, v in batch.items():
                batch[k] = v[state_index]

        return envs, batch

    def train(self):
        self._set_config()
        if self.config.MODEL.task_type == 'rxr':
            self.gt_data = {}
            for role in self.config.TASK_CONFIG.DATASET.ROLES:
                with gzip.open(
                    self.config.TASK_CONFIG.TASK.NDTW.GT_PATH.format(
                        split=self.split, role=role
                    ), "rt") as f:
                    self.gt_data.update(json.load(f))

        observation_space, action_space = self._init_envs()
        start_iter = self._initialize_policy(
            self.config,
            self.config.IL.load_from_ckpt,
            observation_space=observation_space,
            action_space=action_space,
        )

        total_iter = self.config.IL.iters
        log_every  = self.config.IL.log_every
        self.eval_every = int(os.environ.get("ST_EVAL_EVERY", "2000"))
        self.eval_episodes = int(os.environ.get("ST_EVAL_EPISODES", "200"))
        if self.eval_every < log_every or self.eval_episodes < 1:
            raise ValueError("ST_EVAL_EVERY must be >= IL.log_every and ST_EVAL_EPISODES >= 1")
        os.makedirs(self.config.CHECKPOINT_FOLDER, exist_ok=True)
        writer     = TensorboardWriter(self.config.TENSORBOARD_DIR if self.local_rank < 1 else None)

        self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.scaler = GradScaler(enabled=self.amp_dtype == torch.float16,
                                 init_scale=1024)
        if getattr(self, "resume_scaler_state", None) is not None:
            self.scaler.load_state_dict(self.resume_scaler_state)
        logger.info(f"Online autocast dtype: {self.amp_dtype}")
        logger.info('Traning Starts... GOOD LUCK!')
        for idx in range(start_iter, total_iter, log_every):
            interval = min(log_every, max(total_iter-idx, 0))
            cur_iter = idx + interval

            sample_ratio = self.config.IL.sample_ratio ** (idx // self.config.IL.decay_interval + 1)
            # sample_ratio = self.config.IL.sample_ratio ** (idx // self.config.IL.decay_interval)
            logs = self._train_interval(interval, self.config.IL.ml_weight, sample_ratio)

            if self.local_rank < 1:
                loss_str = f'iter {cur_iter}: '
                for k, v in logs.items():
                    logs[k] = np.mean(v)
                    loss_str += f'{k}: {logs[k]:.3f}, '
                    writer.add_scalar(f'loss/{k}', logs[k], cur_iter)
                logger.info(loss_str)
            if cur_iter % self.eval_every == 0 or cur_iter == total_iter:
                if self.world_size > 1:
                    distr.barrier()
                if self.local_rank == 0:
                    self.save_checkpoint(cur_iter)
                if self.world_size > 1:
                    distr.barrier()
        
    def _train_interval(self, interval, ml_weight, sample_ratio):
        self.policy.train()
        if self.world_size > 1:
            self.policy.net.module.rgb_encoder.eval()
            self.policy.net.module.depth_encoder.eval()
        else:
            self.policy.net.rgb_encoder.eval()
            self.policy.net.depth_encoder.eval()
        self.waypoint_predictor.eval()

        if self.local_rank < 1:
            pbar = tqdm.trange(interval, leave=False, dynamic_ncols=True)
        else:
            pbar = range(interval)
        self.logs = defaultdict(list)

        for idx in pbar:
            self.optimizer.zero_grad()
            self.loss = 0.

            with autocast(dtype=self.amp_dtype):
                self.rollout('train', ml_weight, sample_ratio)
            self.scaler.scale(self.loss).backward() # self.loss.backward()
            if self.manual_gradient_sync:
                average_gradients_after_backward(self.policy.parameters())
            self.scaler.step(self.optimizer)        # self.optimizer.step()
            self.scaler.update()

            if self.local_rank < 1:
                pbar.set_postfix({'iter': f'{idx+1}/{interval}'})
            
        return deepcopy(self.logs)

    @torch.no_grad()
    def _validation_episode_ids(self):
        """Choose a fixed, scene-balanced validation subset."""
        count = self.config.EVAL.EPISODE_COUNT
        if count < 0 or count >= len(self.traj):
            return self.traj
        path = self.config.TASK_CONFIG.DATASET.DATA_PATH.format(
            split=self.config.EVAL.SPLIT
        )
        with gzip.open(path, "rt") as handle:
            episodes = json.load(handle)["episodes"]
        allowed = set(map(str, self.traj))
        scenes = defaultdict(list)
        for episode in episodes:
            episode_id = str(episode["episode_id"])
            if episode_id in allowed:
                scenes[episode["scene_id"]].append(episode_id)
        if not scenes:
            raise RuntimeError(f"No validation episodes matched {path}")
        rng = random.Random(20261120)
        for ids in scenes.values():
            rng.shuffle(ids)
        selected = []
        scene_names = sorted(scenes)
        while len(selected) < count:
            progressed = False
            for scene in scene_names:
                if scenes[scene] and len(selected) < count:
                    selected.append(scenes[scene].pop())
                    progressed = True
            if not progressed:
                break
        if len(selected) != count:
            raise RuntimeError(f"Requested {count} validation episodes, found {len(selected)}")
        logger.info(f"Fixed {self.config.EVAL.SPLIT} subset: {len(selected)} episodes across {len(scene_names)} scenes")
        return selected

    @torch.no_grad()
    def _eval_checkpoint(
        self,
        checkpoint_path: str,
        writer: TensorboardWriter,
        checkpoint_index: int = 0,
    ):
        if self.local_rank < 1:
            logger.info(f"checkpoint_path: {checkpoint_path}")
        self.config.defrost()
        self.config.defrost() 
        self.config.TASK_CONFIG.ENVIRONMENT.ITERATOR_OPTIONS.SHUFFLE = False
        self.config.TASK_CONFIG.ENVIRONMENT.ITERATOR_OPTIONS.MAX_SCENE_REPEAT_STEPS = -1
        self.config.IL.ckpt_to_load = checkpoint_path
        if self.config.VIDEO_OPTION:
            self.config.TASK_CONFIG.TASK.MEASUREMENTS.append("TOP_DOWN_MAP_VLNCE")
            self.config.TASK_CONFIG.TASK.MEASUREMENTS.append("DISTANCE_TO_GOAL")
            self.config.TASK_CONFIG.TASK.MEASUREMENTS.append("SUCCESS")
            self.config.TASK_CONFIG.TASK.MEASUREMENTS.append("SPL")
            os.makedirs(self.config.VIDEO_DIR, exist_ok=True)
            shift = 0.
            orient_dict = {
                'Back': [0, math.pi + shift, 0],            # Back
                'Down': [-math.pi / 2, 0 + shift, 0],       # Down
                'Front':[0, 0 + shift, 0],                  # Front
                'Right':[0, math.pi / 2 + shift, 0],        # Right
                'Left': [0, 3 / 2 * math.pi + shift, 0],    # Left
                'Up':   [math.pi / 2, 0 + shift, 0],        # Up
            }
            sensor_uuids = []
            H = 224
            for sensor_type in ["RGB"]:
                sensor = getattr(self.config.TASK_CONFIG.SIMULATOR, f"{sensor_type}_SENSOR")
                for camera_id, orient in orient_dict.items():
                    camera_template = f"{sensor_type}{camera_id}"
                    camera_config = deepcopy(sensor)
                    camera_config.WIDTH = H
                    camera_config.HEIGHT = H
                    camera_config.ORIENTATION = orient
                    camera_config.UUID = camera_template.lower()
                    camera_config.HFOV = 90
                    sensor_uuids.append(camera_config.UUID)
                    setattr(self.config.TASK_CONFIG.SIMULATOR, camera_template, camera_config)
                    self.config.TASK_CONFIG.SIMULATOR.AGENT_0.SENSORS.append(camera_template)
        self.config.freeze()
        
        if self.config.EVAL.SAVE_RESULTS:
            fname = os.path.join(
                self.config.RESULTS_DIR,
                f"stats_ckpt_{checkpoint_index}_{self.config.TASK_CONFIG.DATASET.SPLIT}.json",
            )
            if os.path.exists(fname) and not os.path.isfile(self.config.EVAL.CKPT_PATH_DIR):
                print("skipping -- evaluation exists.")
                return
        validation_ids = self._validation_episode_ids()
        self.envs = construct_envs(
            self.config, 
            get_env_class(self.config.ENV_NAME),
            episodes_allowed=validation_ids,
            auto_reset_done=False, # unseen: 11006 
        )
        dataset_length = sum(self.envs.number_of_episodes)
        print('local rank:', self.local_rank, '|', 'dataset length:', dataset_length)

        self.obs_transforms = get_active_obs_transforms(self.config)
        observation_space = apply_obs_transforms_obs_space(
            self.envs.observation_spaces[0], self.obs_transforms
        )
        self._initialize_policy(
            self.config,
            load_from_ckpt=True,
            observation_space=observation_space,
            action_space=self.envs.action_spaces[0],
        )
        self.policy.eval()
        self.waypoint_predictor.eval()

        if self.config.EVAL.EPISODE_COUNT == -1:
            eps_to_eval = sum(self.envs.number_of_episodes)
        else:
            eps_to_eval = min(self.config.EVAL.EPISODE_COUNT, sum(self.envs.number_of_episodes))
        self.stat_eps = {}
        self.pbar = tqdm.tqdm(total=eps_to_eval) if self.config.use_pbar else None

        while len(self.stat_eps) < eps_to_eval:
            self.rollout('eval')
        self.envs.close()

        if self.world_size > 1:
            distr.barrier()
        aggregated_states = {}
        num_episodes = len(self.stat_eps)
        for stat_key in next(iter(self.stat_eps.values())).keys():
            aggregated_states[stat_key] = (
                sum(v[stat_key] for v in self.stat_eps.values()) / num_episodes
            )
        total = torch.tensor(num_episodes).cuda()
        if self.world_size > 1:
            distr.reduce(total,dst=0)
        total = total.item()

        if self.world_size > 1:
            logger.info(f"rank {self.local_rank}'s {num_episodes}-episode results: {aggregated_states}")
            for k,v in aggregated_states.items():
                v = torch.tensor(v*num_episodes).cuda()
                cat_v = gather_list_and_concat(v,self.world_size)
                v = (sum(cat_v)/total).item()
                aggregated_states[k] = v
        
        split = self.config.TASK_CONFIG.DATASET.SPLIT
        fname = os.path.join(
            self.config.RESULTS_DIR,
            f"stats_ep_ckpt_{checkpoint_index}_{split}_r{self.local_rank}_w{self.world_size}.json",
        )
        with open(fname, "w") as f:
            json.dump(self.stat_eps, f, indent=2)

        if self.local_rank < 1:
            if self.config.EVAL.SAVE_RESULTS:
                fname = os.path.join(
                    self.config.RESULTS_DIR,
                    f"stats_ckpt_{checkpoint_index}_{split}.json",
                )
                with open(fname, "w") as f:
                    json.dump(aggregated_states, f, indent=2)

            logger.info(f"Episodes evaluated: {total}")
            checkpoint_num = checkpoint_index + 1
            for k, v in aggregated_states.items():
                logger.info(f"Average episode {k}: {v:.6f}")
                writer.add_scalar(f"eval_{k}/{split}", v, checkpoint_num)

    @torch.no_grad()
    def inference(self):
        checkpoint_path = self.config.INFERENCE.CKPT_PATH
        logger.info(f"checkpoint_path: {checkpoint_path}")
        self.config.defrost()
        self.config.defrost() 
        self.config.IL.ckpt_to_load = checkpoint_path
        self.config.TASK_CONFIG.DATASET.SPLIT = self.config.INFERENCE.SPLIT
        self.config.TASK_CONFIG.DATASET.ROLES = ["guide"]
        self.config.TASK_CONFIG.DATASET.LANGUAGES = self.config.INFERENCE.LANGUAGES
        self.config.TASK_CONFIG.ENVIRONMENT.ITERATOR_OPTIONS.SHUFFLE = False
        self.config.TASK_CONFIG.ENVIRONMENT.ITERATOR_OPTIONS.MAX_SCENE_REPEAT_STEPS = -1
        self.config.TASK_CONFIG.TASK.MEASUREMENTS = ['POSITION_INFER']
        self.config.TASK_CONFIG.TASK.SENSORS = [s for s in self.config.TASK_CONFIG.TASK.SENSORS if "INSTRUCTION" in s]
        self.config.SIMULATOR_GPU_IDS = [self.config.SIMULATOR_GPU_IDS[self.config.local_rank]]
        # if choosing image
        resize_config = self.config.RL.POLICY.OBS_TRANSFORMS.RESIZER_PER_SENSOR.SIZES
        crop_config = self.config.RL.POLICY.OBS_TRANSFORMS.CENTER_CROPPER_PER_SENSOR.SENSOR_CROPS
        task_config = self.config.TASK_CONFIG
        camera_orientations = get_camera_orientations12()
        for sensor_type in ["RGB", "DEPTH"]:
            resizer_size = dict(resize_config)[sensor_type.lower()]
            cropper_size = dict(crop_config)[sensor_type.lower()]
            sensor = getattr(task_config.SIMULATOR, f"{sensor_type}_SENSOR")
            for action, orient in camera_orientations.items():
                camera_template = f"{sensor_type}_{action}"
                camera_config = deepcopy(sensor)
                camera_config.ORIENTATION = camera_orientations[action]
                camera_config.UUID = camera_template.lower()
                setattr(task_config.SIMULATOR, camera_template, camera_config)
                task_config.SIMULATOR.AGENT_0.SENSORS.append(camera_template)
                resize_config.append((camera_template.lower(), resizer_size))
                crop_config.append((camera_template.lower(), cropper_size))
        self.config.RL.POLICY.OBS_TRANSFORMS.RESIZER_PER_SENSOR.SIZES = resize_config
        self.config.RL.POLICY.OBS_TRANSFORMS.CENTER_CROPPER_PER_SENSOR.SENSOR_CROPS = crop_config
        self.config.TASK_CONFIG = task_config
        self.config.SENSORS = task_config.SIMULATOR.AGENT_0.SENSORS
        self.config.freeze()

        torch.cuda.set_device(self.device)
        self.world_size = self.config.GPU_NUMBERS
        self.local_rank = self.config.local_rank
        if self.world_size > 1:
            distr.init_process_group(backend='nccl', init_method='env://')
            self.device = self.config.TORCH_GPU_IDS[self.local_rank]
            torch.cuda.set_device(self.device)
            self.config.defrost()
            self.config.TORCH_GPU_ID = self.config.TORCH_GPU_IDS[self.local_rank]
            self.config.freeze()
        self.traj = self.collect_infer_traj()

        self.envs = construct_envs(
            self.config, 
            get_env_class(self.config.ENV_NAME),
            episodes_allowed=self.traj,
            auto_reset_done=False,
        )

        self.obs_transforms = get_active_obs_transforms(self.config)
        observation_space = apply_obs_transforms_obs_space(
            self.envs.observation_spaces[0], self.obs_transforms
        )
        self._initialize_policy(
            self.config,
            load_from_ckpt=True,
            observation_space=observation_space,
            action_space=self.envs.action_spaces[0],
        )
        self.policy.eval()
        self.waypoint_predictor.eval()

        if self.config.INFERENCE.EPISODE_COUNT == -1:
            eps_to_infer = sum(self.envs.number_of_episodes)
        else:
            eps_to_infer = min(self.config.INFERENCE.EPISODE_COUNT, sum(self.envs.number_of_episodes))
        self.path_eps = defaultdict(list)
        self.inst_ids: Dict[str, int] = {}   # transfer submit format
        self.pbar = tqdm.tqdm(total=eps_to_infer)

        while len(self.path_eps) < eps_to_infer:
            self.rollout('infer')
        self.envs.close()

        if self.world_size > 1:
            aggregated_path_eps = [None for _ in range(self.world_size)]
            distr.all_gather_object(aggregated_path_eps, self.path_eps)
            tmp_eps_dict = {}
            for x in aggregated_path_eps:
                tmp_eps_dict.update(x)
            self.path_eps = tmp_eps_dict

            aggregated_inst_ids = [None for _ in range(self.world_size)]
            distr.all_gather_object(aggregated_inst_ids, self.inst_ids)
            tmp_inst_dict = {}
            for x in aggregated_inst_ids:
                tmp_inst_dict.update(x)
            self.inst_ids = tmp_inst_dict


        if self.config.MODEL.task_type == "r2r":
            with open(self.config.INFERENCE.PREDICTIONS_FILE, "w") as f:
                json.dump(self.path_eps, f, indent=2)
            logger.info(f"Predictions saved to: {self.config.INFERENCE.PREDICTIONS_FILE}")
        else:  # use 'rxr' format for rxr-habitat leaderboard
            preds = []
            for k,v in self.path_eps.items():
                # save only positions that changed
                path = [v[0]["position"]]
                for p in v[1:]:
                    if p["position"] != path[-1]: path.append(p["position"])
                preds.append({"instruction_id": self.inst_ids[k], "path": path})
            preds.sort(key=lambda x: x["instruction_id"])
            with jsonlines.open(self.config.INFERENCE.PREDICTIONS_FILE, mode="w") as writer:
                writer.write_all(preds)
            logger.info(f"Predictions saved to: {self.config.INFERENCE.PREDICTIONS_FILE}")

    def get_heatmap(self, ang_id, dis_id):
        path_matrix = np.zeros((120, 12), dtype=float)
        
        path_matrix[ang_id, dis_id] = 1
        gau_temp_in = np.concatenate(
        (
            np.zeros((120,10)),
            path_matrix,
            np.zeros((120,10)),
        ), axis=1)

        gau_target = gaussian_filter(
            gau_temp_in,
            sigma=(7,5),
            mode='wrap',
        )

        gau_target = gau_target[:, 10:10+12]
        gau_target_maxnorm = gau_target / gau_target.max()
        gau_target = 10. * gau_target_maxnorm

        path_matrix = gau_target
        return path_matrix

    def get_pos_ori(self):
        pos_ori = self.envs.call(['get_pos_ori']*self.envs.num_envs)
        pos = [x[0] for x in pos_ori]
        ori = [x[1] for x in pos_ori]
        return pos, ori

    def get_value_map(self, mode, all_txt_masks, all_txt_embeds, not_done_index, batch, gmaps, prev_vp, stepk, waypoint_mode):
        txt_masks = all_txt_masks[not_done_index]
        txt_embeds = all_txt_embeds[not_done_index]
        
        # cand waypoint prediction
        wp_outputs = self.valuemap_predictor.net(
            mode = waypoint_mode,
            waypoint_predictor = self.waypoint_predictor,
            observations = batch,
            in_train = (mode == 'train' and self.config.IL.waypoint_aug),
        )

        # graph representation
        vp_inputs = self._vp_feature_variable(wp_outputs)
        vp_inputs.update({
            'mode': 'panorama',
        })
        pano_embeds, pano_masks = self.valuemap_predictor.net(**vp_inputs)
        avg_pano_embeds = torch.sum(pano_embeds * pano_masks.unsqueeze(2), 1) / \
                            torch.sum(pano_masks, 1, keepdim=True)

        # get vp_id, vp_pos of cur_node and cand_ndoe
        cur_pos, cur_ori = self.get_pos_ori()
        cur_vp, cand_vp, cand_pos = [], [], []
        for i in range(self.envs.num_envs):
            cur_vp_i, cand_vp_i, cand_pos_i = self.value_gmaps[i].identify_node(
                cur_pos[i], cur_ori[i], wp_outputs['cand_angles'][i], wp_outputs['cand_distances'][i]
            )
            cur_vp.append(cur_vp_i)
            cand_vp.append(cand_vp_i)
            cand_pos.append(cand_pos_i)
        
        # pointcloud representation
        pc, pc_mask, pc_feat = self.lift(cur_pos, cur_ori, wp_outputs['pano_rgb_grid'], wp_outputs['pano_depth_grid'])
        
        if mode == 'train' or self.config.VIDEO_OPTION:
            cand_real_pos = []
            for i in range(self.envs.num_envs):
                cand_real_pos_i = [
                    self.envs.call_at(i, "get_cand_real_pos", {"angle": ang, "forward": dis})
                    for ang, dis in zip(wp_outputs['cand_angles'][i], wp_outputs['cand_distances'][i])
                ]
                cand_real_pos.append(cand_real_pos_i)
        else:
            cand_real_pos = [None] * self.envs.num_envs
        ori_gmap = copy.deepcopy(self.value_gmaps)
        for i in range(self.envs.num_envs):
            cur_embeds = avg_pano_embeds[i]
            cand_embeds = pano_embeds[i][vp_inputs['nav_types'][i]==1]
            self.value_gmaps[i].update_graph(prev_vp[i], stepk+1,
                                        cur_vp[i], cur_pos[i], cur_embeds,
                                        cand_vp[i], cand_pos[i], cand_embeds,
                                        cand_real_pos[i])
            

            self.value_gmaps[i].update_node_pc(cur_vp[i], pc[i], pc_mask[i], pc_feat[i])

        # navigation variable
        nav_inputs = self._nav_gmap_variable(cur_vp, cur_pos, cur_ori, self.value_gmaps)
        nav_inputs.update(self._nav_bev_variable(cur_vp, cur_pos, cur_ori, self.value_gmaps))
        nav_inputs.update({
            'mode': 'navigation',
            'txt_embeds': txt_embeds,
            'txt_masks': txt_masks,
            'gmaps': self.value_gmaps,
            'batch_cur_vp': cur_vp,
            "update_graph": False,
        })
        no_vp_left = nav_inputs.pop('no_vp_left')

        # feed into the model
        nav_outs = self.valuemap_predictor.net(**nav_inputs)
        path_map = nav_outs['path_map']
        #if VALUE_MAP:
        batch_cand_coords = nav_outs['batch_cand_coords']
        '''
        for bs in range(batch_cand_coords.shape[0]):
            idd = torch.argmax(nav_outs['local_logits']).item()
            if idd >= 0:
                #cand_ang_id = batch_cand_coords[0][bs][idd]
                #cand_dis_id = batch_cand_coords[1][bs][idd]
                #cand_path_map = self.get_heatmap(cand_ang_id, cand_dis_id)
                cand_coord_id = batch_cand_coords[bs][idd]

                map_dim = self.bev_detail_dim*self.bev_dim
                path_matrix = np.zeros([map_dim, map_dim])
                path_matrix[cand_coord_id[0], cand_coord_id[1]] = 1
                gau_target = gaussian_filter(
                    path_matrix,
                    sigma=(2,2),
                    mode='wrap',
                )

                gau_target_maxnorm = gau_target / gau_target.max()
                gau_target = 10. * gau_target_maxnorm
                
                
                fig_path2 = './' + 'truecandmap'
                fig2 = sns.heatmap(gau_target.T, cbar=False, square=True)
                scatter_fig2 = fig2.get_figure()
                scatter_fig2.savefig(fig_path2, dpi = 400)
        '''   


        self.value_gmaps = ori_gmap
        path_map = torch.from_numpy(path_map).to(self.device)
        return path_map, wp_outputs['knowledge_map']

    
    def add_motion_blur(self, rgb, depth):
        """
        添加运动模糊效果
        Args:
            rgb: (224, 224, 3) RGB tensor
            depth: (256, 256, 1) Depth tensor
        Returns:
            blurred_rgb: (224, 224, 3) 
            blurred_depth: (256, 256, 1)
        """
        def apply_blur(tensor, kernel_size, angle):
            kernel = torch.zeros((kernel_size, kernel_size))
            angle = math.radians(angle)
            dx = math.cos(angle)
            dy = math.sin(angle)
            
            center = (kernel_size - 1) / 2
            for i in range(kernel_size):
                x = center + (i - center) * dx
                y = center + (i - center) * dy
                if 0 <= x < kernel_size and 0 <= y < kernel_size:
                    kernel[int(y), int(x)] = 1
            kernel /= kernel.sum()
            
            kernel = kernel.view(1, 1, kernel_size, kernel_size).to(tensor.device)
            
            blurred_channels = []
            for c in range(tensor.shape[2]):
                channel = tensor[..., c].unsqueeze(0).unsqueeze(0).float()  # (1, 1, H, W)
                blurred_channel = F.conv2d(channel, kernel, 
                                           padding=kernel_size // 2)
                blurred_channels.append(blurred_channel.squeeze(0).squeeze(0))
            blurred = torch.stack(blurred_channels, dim=-1)
            return blurred
        
        kernel_size = random.choice([15, 17, 19, 21])
        angle = random.uniform(0, 180)
        
        blurred_rgb = apply_blur(rgb, kernel_size, angle)
        blurred_depth = apply_blur(depth, kernel_size, angle)
        
        blurred_rgb = (blurred_rgb - blurred_rgb.min()) / (blurred_rgb.max() - blurred_rgb.min())
        
        return blurred_rgb, blurred_depth

    def add_occlusion(self, rgb, depth):
        """
        Args:
            rgb: (224, 224, 3) RGB tensor
            depth: (256, 256, 1) Depth tensor
        Returns:
            occluded_rgb: (224, 224, 3)
            occluded_depth: (256, 256, 1)
        """
        h_rgb, w_rgb = rgb.shape[:2]
        occ_h = random.randint(int(h_rgb*0.1), int(h_rgb*0.3))
        occ_w = random.randint(int(w_rgb*0.1), int(w_rgb*0.3))
        x = random.randint(0, w_rgb - occ_w)
        y = random.randint(0, h_rgb - occ_h)
        
        occluded_rgb = rgb.clone()
        occluded_rgb[y:y+occ_h, x:x+occ_w] = 0
        
        scale_x = depth.shape[1] / w_rgb
        scale_y = depth.shape[0] / h_rgb
        
        x_d = int(x * scale_x)
        y_d = int(y * scale_y)
        occ_w_d = int(occ_w * scale_x)
        occ_h_d = int(occ_h * scale_y)
        
        x_d = min(x_d, depth.shape[1] - occ_w_d)
        y_d = min(y_d, depth.shape[0] - occ_h_d)
        
        occluded_depth = depth.clone()
        occluded_depth[y_d:y_d+occ_h_d, x_d:x_d+occ_w_d] = 0
        
        return occluded_rgb, occluded_depth
    
    def plot_rgb_and_depth(self, rgb_image, depth_image, name=None, save=False):
        rgb_image = rgb_image.cpu().numpy()
        depth_image = depth_image.cpu().numpy()
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))

        axes[0].imshow(rgb_image)
        axes[0].set_title('RGB Image')
        axes[0].axis('off')
 
        depth_image_2d = depth_image.squeeze(-1)
        im = axes[1].imshow(depth_image_2d, cmap='gray')
        axes[1].set_title('Depth Image')
        axes[1].axis('off')

        if save:
            save_folder = './' 
            file_name = name + '.jpg'
            save_path = f'{save_folder}/{file_name}'

            plt.savefig(save_path)
        else:
            plt.show()

    def get_nodes(self, connections):
        all_nodes = set()
        for nodes_list in connections.values():
            for node in nodes_list:
                all_nodes.add(node)
        return sorted(all_nodes)

    def delete_ghost_node(self, nodes, connections, probability=0.1, mode=None):
        
        if mode == 'overload' and random.random() < probability:
            if nodes:
                first_node = next(iter(nodes))
                adjacent_ghost_nodes = [ghost for ghost, nodes_list in connections.items() if first_node in nodes_list]
                if adjacent_ghost_nodes:
                    node_to_delete = random.choice(adjacent_ghost_nodes)
                    del connections[node_to_delete]
                    return connections, node_to_delete
        elif mode == 'lost' and random.random() < probability:
            if connections:
                node_to_delete = random.choice(list(connections.keys()))
                del connections[node_to_delete]
                return connections, node_to_delete
        else:
            return connections, ''

    def process_image_with_probability(self, rgb, depth, probability=0.1, mode=None):

        if mode == 'motion' and random.random() < probability:
            blurred_rgb, blurred_depth = self.add_motion_blur(rgb, depth)
            print("!!!motion noise")
            return blurred_rgb, blurred_depth
        elif mode == 'occ' and random.random() < probability:
            occluded_rgb, occluded_depth = self.add_occlusion(rgb, depth)
            print("!!!occ noise")
            return occluded_rgb, occluded_depth
        else:
            return rgb, depth

    def rollout(self, mode, ml_weight=None, sample_ratio=None):
        if mode == 'train':
            feedback = 'sample'
        elif mode == 'eval' or mode == 'infer':
            feedback = 'argmax'
        else:
            raise NotImplementedError

        motion_reselection = (
            mode != 'train'
            and os.environ.get('ST_MOTION_RESELECT', '0').lower() in ('1', 'true', 'yes')
        )
        if motion_reselection and self.config.IL.back_algo != 'teleport':
            raise ValueError('ST_MOTION_RESELECT requires IL.back_algo=teleport')

        # These optional inference rules use policy logits and graph geometry
        # only.  With no ST_STOP_* variables, the paper's STOP behavior is
        # unchanged.  Training always retains the original sampled policy.
        stop_score_mode = (
            os.environ.get('ST_STOP_SCORE_MODE', 'probability')
            if mode != 'train' else 'probability'
        )
        if stop_score_mode not in ('probability', 'margin'):
            raise ValueError('ST_STOP_SCORE_MODE must be probability or margin')
        stop_return_penalty = (
            float(os.environ.get('ST_STOP_RETURN_PENALTY', '0'))
            if mode != 'train' else 0.0
        )
        if not math.isfinite(stop_return_penalty) or stop_return_penalty < 0:
            raise ValueError('ST_STOP_RETURN_PENALTY must be finite and nonnegative')
        tau_text = os.environ.get('ST_EARLY_STOP_MARGIN') if mode != 'train' else None
        peak_text = os.environ.get('ST_EARLY_STOP_PEAK') if mode != 'train' else None
        early_tau = float(tau_text) if tau_text is not None else None
        early_peak = float(peak_text) if peak_text is not None else None
        if early_tau is not None or early_peak is not None:
            early_min_steps = int(os.environ.get('ST_EARLY_STOP_MIN_STEPS', '3'))
            early_patience = int(os.environ.get('ST_EARLY_STOP_PATIENCE', '2'))
            early_drop = float(os.environ.get('ST_EARLY_STOP_DROP', '0.3'))
        else:
            early_min_steps = early_patience = 0
            early_drop = 0.0
        use_margin = stop_score_mode == 'margin' or early_tau is not None or early_peak is not None

        self.envs.resume_all()
        observations = self.envs.reset()
        self._teacher_geodesic_cache = (
            RolloutGeodesicCache(self.envs.num_envs)
            if mode == 'train' and os.environ.get('ST_CACHE_TEACHER_GEODESICS', '0') == '1'
            else None
        )
        instr_max_len = self.config.IL.max_text_len # r2r 80, rxr 200
        instr_pad_id = 1 if self.config.MODEL.task_type == 'rxr' else 0
        observations = extract_instruction_tokens(
            observations,
            self.config.TASK_CONFIG.TASK.INSTRUCTION_SENSOR_UUID,
            max_length=instr_max_len,
            pad_id=instr_pad_id,
        )
            
        batch = batch_obs(observations, self.device)
        # for bs in range(batch['rgb'].shape[0]):
        #     self.plot_rgb_and_depth(batch['rgb'][bs], batch['depth'][bs])
        #     rgb_add_occlusion, depth_add_occlusion = self.add_occlusion(batch['rgb'][bs], batch['depth'][bs])
        #     self.plot_rgb_and_depth(rgb_add_occlusion, depth_add_occlusion)
        #     rgb_add_motion_blur, depth_add_motion_blur = self.add_motion_blur(batch['rgb'][bs], batch['depth'][bs])
        #     self.plot_rgb_and_depth(rgb_add_motion_blur, depth_add_motion_blur)
        batch = apply_obs_transforms_batch(batch, self.obs_transforms)
        
        if mode == 'eval':
            env_to_pause = [i for i, ep in enumerate(self.envs.current_episodes()) 
                            if ep.episode_id in self.stat_eps]    
            self.envs, batch = self._pause_envs(self.envs, batch, env_to_pause)
            if self.envs.num_envs == 0: return
        if mode == 'infer':
            env_to_pause = [i for i, ep in enumerate(self.envs.current_episodes()) 
                            if ep.episode_id in self.path_eps]    
            self.envs, batch = self._pause_envs(self.envs, batch, env_to_pause)
            if self.envs.num_envs == 0: return
            curr_eps = self.envs.current_episodes()
            for i in range(self.envs.num_envs):
                if self.config.MODEL.task_type == 'rxr':
                    ep_id = curr_eps[i].episode_id
                    k = curr_eps[i].instruction.instruction_id
                    self.inst_ids[ep_id] = int(k)

        # encode instructions
        all_txt_ids = batch['instruction']
        all_txt_masks = (all_txt_ids != instr_pad_id)
        all_txt_embeds = self.policy.net(
            mode='language',
            txt_ids=all_txt_ids,
            txt_masks=all_txt_masks,
        )
        ens_txt_embeds = []
        if mode != 'train':
            for member in self.ens_policies:
                ens_txt_embeds.append(member.net(
                    mode='language',
                    txt_ids=all_txt_ids,
                    txt_masks=all_txt_masks,
                ))
        if motion_reselection and self.ens_policies:
            raise ValueError('ST_MOTION_RESELECT is not supported with an evaluation ensemble')

        loss = 0.
        total_actions = 0.
        not_done_index = list(range(self.envs.num_envs))

        have_real_pos = (mode == 'train' or self.config.VIDEO_OPTION)
        ghost_aug = self.config.IL.ghost_aug if mode == 'train' else 0
        self.gmaps = [GraphMap(have_real_pos, 
                               self.config.IL.loc_noise, 
                               self.config.MODEL.merge_ghost,
                               ghost_aug) for _ in range(self.envs.num_envs)]
        if self.use_GAH:
            self.value_gmaps = [GraphMap(have_real_pos, 
                               self.config.IL.loc_noise, 
                               self.config.MODEL.merge_ghost,
                               ghost_aug) for _ in range(self.envs.num_envs)]
        self.ens_gmaps = []
        if mode != 'train':
            self.ens_gmaps = [
                [GraphMap(have_real_pos,
                          self.config.IL.loc_noise,
                          self.config.MODEL.merge_ghost,
                          ghost_aug) for _ in range(self.envs.num_envs)]
                for _ in self.ens_policies
            ]
        prev_vp = [None] * self.envs.num_envs
        stop_margin_histories = [[] for _ in range(self.envs.num_envs)]
        # Optional hard budget on low-level actions (the VLN-CE protocol
        # allows 500).  The agent counts its own executed actions and stops
        # before a planned move could exceed the budget.
        # Optional "look one step further" rule: a low-confidence STOP (margin
        # of STOP over the best continuation below the threshold) is deferred
        # at most ``veto_max`` times per episode.  The usual termination rule
        # (return to the visited node with the highest STOP score) still
        # applies afterwards, so the deferred position stays a candidate.
        veto_text = os.environ.get('ST_STOP_VETO_MARGIN', '').strip() if mode != 'train' else ''
        veto_margin = float(veto_text) if veto_text else None
        veto_max = int(os.environ.get('ST_STOP_VETO_MAX', '1'))
        # Committee variant: defer a STOP when at most this many models (the
        # primary plus the shadow checkpoints) have STOP as their own best
        # action.  It replaces the margin test when set.
        votes_text = os.environ.get('ST_STOP_VETO_VOTES', '').strip() if mode != 'train' else ''
        veto_votes = int(votes_text) if votes_text else None
        if veto_votes is not None and not self.ens_policies:
            raise ValueError('ST_STOP_VETO_VOTES needs shadow checkpoints (ST_ENSEMBLE_CKPTS)')
        # Second-opinion variant: defer a STOP when a shadow checkpoint's own
        # STOP margin (STOP minus its best continuation) is below this value.
        shadow_text = os.environ.get('ST_STOP_VETO_SHADOW_MARGIN', '').strip() if mode != 'train' else ''
        veto_shadow_margin = float(shadow_text) if shadow_text else None
        if veto_shadow_margin is not None and not self.ens_policies:
            raise ValueError('ST_STOP_VETO_SHADOW_MARGIN needs shadow checkpoints (ST_ENSEMBLE_CKPTS)')
        if sum(x is not None for x in (veto_margin, veto_votes, veto_shadow_margin)) > 1:
            raise ValueError('Choose one STOP deferral rule')
        veto_counts = [0] * self.envs.num_envs
        step_cap_text = os.environ.get('ST_MAX_LOWLEVEL_STEPS', '').strip() if mode != 'train' else ''
        step_cap = int(step_cap_text) if step_cap_text else None
        if step_cap is not None and self.config.IL.back_algo != 'control':
            raise ValueError('ST_MAX_LOWLEVEL_STEPS requires IL.back_algo=control')
        # Optional analysis-only trace.  It may record simulator ground truth
        # (distance to goal) for offline study; nothing in it is ever read
        # back by the policy or the stopping rules.
        diag_dir = os.environ.get('ST_DIAG_DIR', '').strip() if mode == 'eval' else ''
        diag_steps = [[] for _ in range(self.envs.num_envs)] if diag_dir else None

        ep_fpg, ep_fpl, ep_gel, ep_fweight = [[] for v in range(self.envs.num_envs)], [[] for v in range(self.envs.num_envs)], [[] for v in range(self.envs.num_envs)], [[] for v in range(self.envs.num_envs)]
        for stepk in range(self.max_len):
            '''
            #add noise to rgbd
            if self.use_noise:
                # 定义可选的角度列表
                angles = list(range(0, 360, 30))

                # 随机选择一个角度
                selected_angle = 0 #random.choice(angles)

                # 根据选择的角度生成新的字符串
                if selected_angle == 0:
                    new_string_rgb = 'rgb'
                    new_string_depth = 'depth'
                else:
                    new_string_rgb = f'rgb_{selected_angle}'
                    new_string_depth = f'depth_{selected_angle}'
                for bs in range(self.envs.num_envs):
                    #self.plot_rgb_and_depth(batch[new_string_rgb][bs], batch[new_string_depth][bs], name=str(stepk)+'_'+new_string_rgb+'_'+str(bs)+'_'+'ori', save=True)
                    rgb_ = batch[new_string_rgb][bs]
                    depth_ = batch[new_string_depth][bs]
                    mode_lst = ['motion', 'occ']
                    random_mode = random.choice(mode_lst)
                    noise_rgb, noise_depth = self.process_image_with_probability(rgb_, depth_, probability=self.random_noise, mode=random_mode)        
                    batch[new_string_rgb][bs] = noise_rgb
                    batch[new_string_depth][bs] = noise_depth
                    observations[bs][new_string_rgb] = noise_rgb
                    observations[bs][new_string_depth] = noise_depth
                    #self.plot_rgb_and_depth(observations[bs][new_string_rgb], observations[bs][new_string_depth], name=str(stepk)+'_'+new_string_rgb+'_'+str(bs)+'_'+'noise', save=True)
         
            #add noise to history
            if self.use_global_noise:
                for bs in range(self.envs.num_envs):
                    global_mode_lst = ['overload', 'lost']
                    global_random_mode = random.choice(global_mode_lst)
                    #nodes = self.gmaps[bs].graph_nx._node.keys()
                    connections = copy.deepcopy(self.gmaps[bs].ghost_fronts)
                    nodes = self.get_nodes(connections)
                    if nodes:
                        connections_noise, delete_vp = self.delete_ghost_node(nodes, connections, self.global_random_noise, global_random_mode)
                        #self.gmaps[bs].ghost_fronts = connections_noise
                        #self.value_gmaps[bs].ghost_fronts = connections_noise
                        if delete_vp != '':
                            print("!!delete ghost due to "+ global_random_mode)
                            self.gmaps[bs].delete_ghost(delete_vp)
                            #self.value_gmaps[bs].delete_ghost(delete_vp)
            '''

            total_actions += self.envs.num_envs
            txt_masks = all_txt_masks[not_done_index]
            txt_embeds = all_txt_embeds[not_done_index]
            waypoint_mode = self.choose_mode()
            if self.use_GAH:
                # The frozen GAH model is an inference-only guide.  Running it
                # outside the online policy's bf16 autocast also matches the
                # fp32 validation path used to generate its NumPy heatmap.
                with torch.no_grad(), autocast(enabled=False):
                    all_txt_embeds_vm = self.valuemap_predictor.net(
                        mode='language',
                        txt_ids=all_txt_ids,
                        txt_masks=all_txt_masks,
                    )
                    value_map, knowledge_map = self.get_value_map(mode, all_txt_masks, all_txt_embeds_vm, not_done_index, batch, self.value_gmaps, prev_vp, stepk, waypoint_mode)
                #'''
                wp_outputs = self.policy.net(
                    mode = "value_map",
                    value_map = value_map,
                    knowledge_map = knowledge_map,
                    weight = self.GAH_weight,
                    observations = batch,
                    in_train = (mode == 'train' and self.config.IL.waypoint_aug),
                )
                #'''
            else:
                # cand waypoint prediction
                wp_outputs = self.policy.net(
                    mode = waypoint_mode,
                    waypoint_predictor = self.waypoint_predictor,
                    observations = batch,
                    in_train = (mode == 'train' and self.config.IL.waypoint_aug),
                )

            # graph representation
            vp_inputs = self._vp_feature_variable(wp_outputs)
            vp_inputs.update({
                'mode': 'panorama',
            })
            pano_embeds, pano_masks = self.policy.net(**vp_inputs)
            avg_pano_embeds = torch.sum(pano_embeds * pano_masks.unsqueeze(2), 1) / \
                              torch.sum(pano_masks, 1, keepdim=True)
            if self.use_GAH:
                v_pano_embeds, v_pano_masks = self.valuemap_predictor.net(**vp_inputs)
                v_avg_pano_embeds = torch.sum(v_pano_embeds * v_pano_masks.unsqueeze(2), 1) / \
                                torch.sum(v_pano_masks, 1, keepdim=True)

            # get vp_id, vp_pos of cur_node and cand_ndoe
            cur_pos, cur_ori = self.get_pos_ori()
            cur_vp, cand_vp, cand_pos = [], [], []
            for i in range(self.envs.num_envs):
                cur_vp_i, cand_vp_i, cand_pos_i = self.gmaps[i].identify_node(
                    cur_pos[i], cur_ori[i], wp_outputs['cand_angles'][i], wp_outputs['cand_distances'][i]
                )
                cur_vp.append(cur_vp_i)
                cand_vp.append(cand_vp_i)
                cand_pos.append(cand_pos_i)

            # pointcloud representation
            pc, pc_mask, pc_feat = self.lift(cur_pos, cur_ori, wp_outputs['pano_rgb_grid'], wp_outputs['pano_depth_grid'])
            
            if mode == 'train' or self.config.VIDEO_OPTION:
                cand_real_pos = []
                for i in range(self.envs.num_envs):
                    cand_real_pos_i = [
                        self.envs.call_at(i, "get_cand_real_pos", {"angle": ang, "forward": dis})
                        for ang, dis in zip(wp_outputs['cand_angles'][i], wp_outputs['cand_distances'][i])
                    ]
                    cand_real_pos.append(cand_real_pos_i)
            else:
                cand_real_pos = [None] * self.envs.num_envs

            for i in range(self.envs.num_envs):
                cur_embeds = avg_pano_embeds[i]
                cand_embeds = pano_embeds[i][vp_inputs['nav_types'][i]==1]
                self.gmaps[i].update_graph(prev_vp[i], stepk+1,
                                           cur_vp[i], cur_pos[i], cur_embeds,
                                           cand_vp[i], cand_pos[i], cand_embeds,
                                           cand_real_pos[i])
                self.gmaps[i].update_node_pc(cur_vp[i], pc[i], pc_mask[i], pc_feat[i])
            
                if self.use_GAH:
                    v_cur_embeds = v_avg_pano_embeds[i]
                    v_cand_embeds = v_pano_embeds[i][vp_inputs['nav_types'][i]==1]
                    self.value_gmaps[i].update_graph(prev_vp[i], stepk+1,
                                                cur_vp[i], cur_pos[i], v_cur_embeds,
                                                cand_vp[i], cand_pos[i], v_cand_embeds,
                                                cand_real_pos[i])
                    self.value_gmaps[i].update_node_pc(cur_vp[i], pc[i], pc_mask[i], pc_feat[i])


            # navigation variable
            # The canonical (actual-heading) frame is evaluated last so the
            # graph keeps its canonical fused node features.  Optional extra
            # virtual headings only re-express the same observation.
            tta_offsets = self.tta_offsets if mode != 'train' else [0.0]
            use_combo = mode != 'train' and (len(self.ens_policies) > 0 or len(tta_offsets) > 1)
            primary_lps = []
            for tta_offset in tta_offsets:
                nav_ori = cur_ori if tta_offset == 0.0 else [
                    _quat_with_heading_offset(o, tta_offset) for o in cur_ori
                ]
                nav_inputs = self._nav_gmap_variable(cur_vp, cur_pos, nav_ori, self.gmaps)
                nav_inputs.update(self._nav_bev_variable(cur_vp, cur_pos, nav_ori, self.gmaps))
                nav_inputs.update({
                    'mode': 'navigation',
                    'txt_embeds': txt_embeds,
                    'txt_masks': txt_masks,
                    'gmaps': self.gmaps,
                    'batch_cur_vp': cur_vp,
                    "update_graph": False,
                    'use_value_map': False,
                })
                no_vp_left = nav_inputs.pop('no_vp_left')

                # feed into the model
                nav_outs = self.policy.net(**nav_inputs)
                if use_combo:
                    primary_lps.append(F.log_softmax(nav_outs['fused_logits'].float(), 1))
            nav_logits = nav_outs['fused_logits']
            local_logits = nav_outs['local_logits']
            global_logits = nav_outs['global_logits']
            fuse_weights = nav_outs['fuse_weights']

            model_lps = None
            if use_combo:
                tta_weights = [1.0 / len(primary_lps)] * len(primary_lps)
                model_lps = [_combine_log_probs(primary_lps, tta_weights, self.ens_mode)]
                for member, member_gmaps, member_txt in zip(
                    self.ens_policies, self.ens_gmaps, ens_txt_embeds
                ):
                    m_pano_embeds, m_pano_masks = member.net(**vp_inputs)
                    m_avg_pano_embeds = torch.sum(m_pano_embeds * m_pano_masks.unsqueeze(2), 1) / \
                        torch.sum(m_pano_masks, 1, keepdim=True)
                    for i in range(self.envs.num_envs):
                        member_gmaps[i].update_graph(
                            prev_vp[i], stepk+1,
                            cur_vp[i], cur_pos[i], m_avg_pano_embeds[i],
                            cand_vp[i], cand_pos[i],
                            m_pano_embeds[i][vp_inputs['nav_types'][i]==1],
                            cand_real_pos[i])
                        member_gmaps[i].update_node_pc(cur_vp[i], pc[i], pc_mask[i], pc_feat[i])
                    member_lps = []
                    for tta_offset in tta_offsets:
                        nav_ori = cur_ori if tta_offset == 0.0 else [
                            _quat_with_heading_offset(o, tta_offset) for o in cur_ori
                        ]
                        m_nav_inputs = self._nav_gmap_variable(cur_vp, cur_pos, nav_ori, member_gmaps)
                        m_nav_inputs.update(self._nav_bev_variable(cur_vp, cur_pos, nav_ori, member_gmaps))
                        m_nav_inputs.update({
                            'mode': 'navigation',
                            'txt_embeds': member_txt[not_done_index],
                            'txt_masks': txt_masks,
                            'gmaps': member_gmaps,
                            'batch_cur_vp': cur_vp,
                            "update_graph": False,
                            'use_value_map': False,
                        })
                        m_nav_inputs.pop('no_vp_left')
                        if m_nav_inputs['gmap_vp_ids'] != nav_inputs['gmap_vp_ids']:
                            raise RuntimeError('Ensemble member graph diverged from the primary graph')
                        m_outs = member.net(**m_nav_inputs)
                        member_lps.append(F.log_softmax(m_outs['fused_logits'].float(), 1))
                    model_lps.append(_combine_log_probs(member_lps, tta_weights, self.ens_mode))
                if os.environ.get('ST_ENSEMBLE_SHADOW', '0') != '1':
                    nav_logits = _combine_log_probs(model_lps, self.ens_weights, self.ens_mode)

            
            #for kk in range(nav_logits.shape[1]):
            #    if nav_inputs['bev_cand_vpids'][i][kk] is not None:
            #        if not(nav_inputs['bev_cand_vpids'][i][kk].startswith('g')):
            #            nav_logits[i][kk] = -float('inf')
            nav_probs = F.softmax(nav_logits, 1)

            if use_margin:
                # STOP versus the strongest valid continuation is comparable
                # across steps with different numbers of frontier candidates.
                stop_logits = nav_logits[:, 0].detach().cpu().tolist()
                continue_logits = nav_logits[:, 1:].amax(dim=1).detach().cpu().tolist()

            for i, gmap in enumerate(self.gmaps):
                probability = nav_probs[i, 0].data.item()
                if use_margin:
                    margin = stop_score(
                        probability, stop_logits[i], continue_logits[i], mode='margin'
                    )
                    stop_margin_histories[i].append(margin)
                    gmap.node_stop_scores[cur_vp[i]] = (
                        margin if stop_score_mode == 'margin' else probability
                    )
                else:
                    gmap.node_stop_scores[cur_vp[i]] = probability
            
            if self.use_GAH:
                v_nav_inputs = self._nav_gmap_variable(cur_vp, cur_pos, cur_ori, self.value_gmaps)
                v_nav_inputs.update(self._nav_bev_variable(cur_vp, cur_pos, cur_ori, self.value_gmaps)) 
                v_nav_inputs.update({
                    'mode': 'navigation',
                    'txt_embeds': all_txt_embeds_vm[not_done_index],
                    'txt_masks': txt_masks,
                    'gmaps': self.value_gmaps,
                    'batch_cur_vp': cur_vp,
                    "update_graph": True,                })
                vno_vp_left = v_nav_inputs.pop('no_vp_left')
                self.valuemap_predictor.net(**v_nav_inputs)

            # random sample demo
            # logits = torch.randn(nav_inputs['gmap_masks'].shape).cuda()
            # logits.masked_fill_(~nav_inputs['gmap_masks'], -float('inf'))
            # logits.masked_fill_(nav_inputs['gmap_visited_masks'], -float('inf'))

            if mode == 'train' or self.config.VIDEO_OPTION:
                teacher_actions = self._teacher_action_new(nav_inputs['gmap_vp_ids'], no_vp_left)
            if mode == 'train':
                loss += F.cross_entropy(nav_logits, teacher_actions, reduction='sum', ignore_index=-100)

            # determine action
            if feedback == 'sample':
                c = torch.distributions.Categorical(nav_probs)
                a_t = c.sample().detach()
                a_t = torch.where(torch.rand_like(a_t, dtype=torch.float)<=sample_ratio, teacher_actions, a_t)
            elif feedback == 'argmax':
                a_t = nav_logits.argmax(dim=-1)
                l_t = local_logits.argmax(dim=-1)
                g_t = global_logits.argmax(dim=-1)
                cpu_l_t = l_t.cpu().numpy()
                cpu_g_t = g_t.cpu().numpy()
            else:
                raise NotImplementedError
            cpu_a_t = a_t.cpu().numpy()
            argmax_a_t = cpu_a_t.copy()
            if early_tau is not None or early_peak is not None:
                for i in range(self.envs.num_envs):
                    if should_early_stop(
                        stop_margin_histories[i], min_steps=early_min_steps,
                        tau_early=early_tau, peak_threshold=early_peak,
                        patience=early_patience, drop=early_drop,
                    ):
                        cpu_a_t[i] = 0

            vetoed = [False] * self.envs.num_envs
            if veto_margin is not None or veto_votes is not None or veto_shadow_margin is not None:
                for i in range(self.envs.num_envs):
                    if cpu_a_t[i] != 0 or no_vp_left[i] or stepk >= self.max_len - 1:
                        continue
                    if veto_counts[i] >= veto_max:
                        continue
                    row_logits = nav_logits[i].detach().float()
                    if row_logits.numel() < 2:
                        continue
                    best_value, best_index = row_logits[1:].max(dim=0)
                    if not math.isfinite(float(best_value.item())):
                        continue
                    if veto_votes is not None:
                        stop_votes = sum(int(lp[i].argmax().item() == 0) for lp in model_lps)
                        defer = stop_votes <= veto_votes
                    elif veto_shadow_margin is not None:
                        shadow_margins = [
                            float(lp[i, 0].item()) - float(lp[i, 1:].max().item())
                            for lp in model_lps[1:]
                        ]
                        defer = min(shadow_margins) < veto_shadow_margin
                    else:
                        defer = float(row_logits[0].item()) - float(best_value.item()) < veto_margin
                    if defer:
                        cpu_a_t[i] = 1 + int(best_index.item())
                        veto_counts[i] += 1
                        vetoed[i] = True

            diag_rows = None
            if diag_steps is not None:
                diag_rows = []
                for i in range(self.envs.num_envs):
                    row_logits = nav_logits[i].detach().float()
                    cont = row_logits[1:]
                    best_cont = float(cont.max().item()) if cont.numel() else float('-inf')
                    row = {
                        'step': stepk,
                        'vp': cur_vp[i],
                        'pos': [float(x) for x in cur_pos[i]],
                        # analysis only -- never used for a decision
                        'gt_dist': float(self.envs.call_at(i, 'current_dist_to_goal')),
                        'stop_prob': float(nav_probs[i, 0].item()),
                        'stop_margin': float(row_logits[0].item()) - best_cont,
                        'n_ghost': len(self.gmaps[i].ghost_pos),
                        'argmax': int(argmax_a_t[i]),
                        'act': int(cpu_a_t[i]),
                        'l_argmax': int(cpu_l_t[i]),
                        'g_argmax': int(cpu_g_t[i]),
                        'fuse_w': float(fuse_weights[i].item()),
                        'vetoed': bool(vetoed[i]),
                    }
                    if model_lps is not None:
                        row['m_stop_prob'] = [float(lp[i, 0].exp().item()) for lp in model_lps]
                        row['m_argmax'] = [int(lp[i].argmax().item()) for lp in model_lps]
                        row['m_margin'] = [
                            float(lp[i, 0].item()) - (float(lp[i, 1:].max().item()) if lp.shape[1] > 1 else float('-inf'))
                            for lp in model_lps
                        ]
                    diag_rows.append(row)
                    diag_steps[i].append(row)


            # make equiv action
            env_actions = []
            use_tryout = bool(self.config.IL.tryout) if motion_reselection else (
                self.config.IL.tryout
                and not self.config.TASK_CONFIG.SIMULATOR.HABITAT_SIM_V0.ALLOW_SLIDING
            )
            for i, gmap in enumerate(self.gmaps):
                if mode == 'eval':
                    ep_fweight[i].append(fuse_weights[i].item())
                    if cpu_g_t[i] == 0 or cpu_l_t[i] == 0:
                        ep_gel[i].append(cpu_g_t[i] == cpu_l_t[i])
                    else:
                        g_ghost_vp = nav_inputs['gmap_vp_ids'][i][cpu_g_t[i]]
                        l_ghost_vp = nav_inputs['bev_cand_vpids'][i][cpu_l_t[i]]
                        ep_gel[i].append(g_ghost_vp == l_ghost_vp)
                cap_forced = False
                steps_used = None
                if step_cap is not None:
                    steps_used = int(self.envs.call_at(i, 'get_steps_taken'))
                    if not (cpu_a_t[i] == 0 or stepk == self.max_len - 1 or no_vp_left[i]):
                        plan_ghost = nav_inputs['gmap_vp_ids'][i][cpu_a_t[i]]
                        _, plan_front = gmap.front_to_ghost_dist(plan_ghost)
                        plan_route = [gmap.node_pos[vp] for vp in gmap.shortest_path[cur_vp[i]][plan_front][1:]]
                        plan_route.append(gmap.ghost_aug_pos[plan_ghost])
                        # keep one action in reserve for the final STOP
                        if steps_used + _path_cost_upper(cur_pos[i], plan_route) + 1 > step_cap:
                            cap_forced = True
                if cpu_a_t[i] == 0 or stepk == self.max_len - 1 or no_vp_left[i] or cap_forced:
                    if mode == 'eval':
                        ep_fpg[i].append(float(cpu_a_t[i] == cpu_g_t[i]))
                        ep_fpl[i].append(float(cpu_a_t[i] == cpu_l_t[i]))
                    # stop at node with max stop_prob
                    if stop_score_mode != 'probability' or stop_return_penalty:
                        return_distances = (
                            gmap.shortest_dist[cur_vp[i]] if stop_return_penalty else None
                        )
                        stop_vp = choose_stop_node(
                            gmap.node_stop_scores, return_distances,
                            stop_return_penalty,
                        )
                    else:
                        vp_stop_scores = [(vp, score) for vp, score in gmap.node_stop_scores.items()]
                        stop_scores = [s[1] for s in vp_stop_scores]
                        stop_vp = vp_stop_scores[np.argmax(stop_scores)][0]
                    cap_stay = False
                    if step_cap is not None and stop_vp != cur_vp[i]:
                        return_route = [gmap.node_pos[vp] for vp in gmap.shortest_path[cur_vp[i]][stop_vp][1:]]
                        if steps_used + _path_cost_upper(cur_pos[i], return_route) + 1 > step_cap:
                            stop_vp = cur_vp[i]
                            cap_stay = True
                    stop_pos = gmap.node_pos[stop_vp]
                    if diag_rows is not None:
                        if cap_forced:
                            reason = 'cap'
                        elif argmax_a_t[i] == 0:
                            reason = 'argmax'
                        elif cpu_a_t[i] == 0:
                            reason = 'early'
                        elif no_vp_left[i]:
                            reason = 'novp'
                        else:
                            reason = 'maxlen'
                        diag_rows[i]['cap_stay'] = cap_stay
                        diag_rows[i]['steps_used'] = steps_used
                        diag_rows[i]['stop_reason'] = reason
                        diag_rows[i]['stop_vp'] = stop_vp
                        diag_rows[i]['node_stop_scores'] = {
                            vp: float(score) for vp, score in gmap.node_stop_scores.items()
                        }
                        diag_rows[i]['back_dist'] = float(gmap.shortest_dist[cur_vp[i]][stop_vp])
                    if self.config.IL.back_algo == 'control':
                        back_path = [(vp, gmap.node_pos[vp]) for vp in gmap.shortest_path[cur_vp[i]][stop_vp]]
                        back_path = back_path[1:]
                    else:
                        back_path = None
                    vis_info = {
                            'nodes': list(gmap.node_pos.values()),
                            'ghosts': list(gmap.ghost_aug_pos.values()),
                            'predict_ghost': stop_pos,
                    }
                    env_actions.append(
                        {
                            'action': {
                                'act': 0,
                                'cur_vp': cur_vp[i],
                                'stop_vp': stop_vp, 'stop_pos': stop_pos,
                                'back_path': back_path,
                                'tryout': use_tryout,
                            },
                            'vis_info': vis_info,
                            'obs': observations[i]
                        }
                    )
                else:
                    ghost_vp = nav_inputs['gmap_vp_ids'][i][cpu_a_t[i]]
                    #ghost_vp = nav_inputs['bev_cand_vpids'][i][cpu_a_t[i]]
                    if mode == 'eval':
                        if cpu_g_t[i] != 0:
                            g_ghost_vp = nav_inputs['gmap_vp_ids'][i][cpu_g_t[i]]
                        else: 
                            g_ghost_vp = 'stop'
                        if cpu_l_t[i] != 0:
                            l_ghost_vp = nav_inputs['bev_cand_vpids'][i][cpu_l_t[i]]
                        else: 
                            l_ghost_vp = 'stop'
                        ep_fpg[i].append(float(ghost_vp == g_ghost_vp))
                        ep_fpl[i].append(float(ghost_vp == l_ghost_vp))

                    ghost_pos = gmap.ghost_aug_pos[ghost_vp]
                    _, front_vp = gmap.front_to_ghost_dist(ghost_vp)
                    front_pos = gmap.node_pos[front_vp]
                    if diag_rows is not None:
                        diag_rows[i]['ghost_vp'] = ghost_vp
                        diag_rows[i]['ghost_pos'] = [float(x) for x in ghost_pos]
                        diag_rows[i]['front_vp'] = front_vp
                        diag_rows[i]['front_dist'] = float(gmap.shortest_dist[cur_vp[i]][front_vp])
                    if self.config.VIDEO_OPTION:
                        teacher_action_cpu = teacher_actions[i].cpu().item()
                        if teacher_action_cpu in [0, -100]:
                            teacher_ghost = None
                        else:
                            teacher_ghost = gmap.ghost_aug_pos[nav_inputs['gmap_vp_ids'][i][teacher_action_cpu]]
                        vis_info = {
                            'nodes': list(gmap.node_pos.values()),
                            'ghosts': list(gmap.ghost_aug_pos.values()),
                            'predict_ghost': ghost_pos,
                            'teacher_ghost': teacher_ghost,
                        }
                    else:
                        vis_info = None
                    # teleport to front, then forward to ghost
                    if self.config.IL.back_algo == 'control':
                        back_path = [(vp, gmap.node_pos[vp]) for vp in gmap.shortest_path[cur_vp[i]][front_vp]]
                        back_path = back_path[1:]
                    else:
                        back_path = None
                    env_actions.append(
                        {
                            'action': {
                                'act': 4,
                                'cur_vp': cur_vp[i],
                                'front_vp': front_vp, 'front_pos': front_pos,
                                'ghost_vp': ghost_vp, 'ghost_pos': ghost_pos,
                                'back_path': back_path,
                                'tryout': use_tryout,
                            },
                            'vis_info': vis_info,
                            'obs': observations[i]
                        }
                    )
                    if motion_reselection:
                        vp_ids = nav_inputs['gmap_vp_ids'][i]
                        scores = nav_logits[i].detach().cpu().tolist()[:len(vp_ids)]
                        attempt_indices = ranked_ghost_attempts(cpu_a_t[i], vp_ids, scores)
                        attempts = [{
                            'front_vp': front_vp,
                            'front_pos': front_pos,
                            'ghost_vp': ghost_vp,
                            'ghost_pos': ghost_pos,
                            'back_path': back_path,
                            'tryout': use_tryout,
                        }]
                        for second_index in attempt_indices[1:]:
                            second_ghost = vp_ids[second_index]
                            _, second_front = gmap.front_to_ghost_dist(second_ghost)
                            attempts.append({
                                'front_vp': second_front,
                                'front_pos': gmap.node_pos[second_front],
                                'ghost_vp': second_ghost,
                                'ghost_pos': gmap.ghost_aug_pos[second_ghost],
                                'back_path': None,
                                'tryout': use_tryout,
                            })
                        env_actions[-1]['action']['motion_reselection'] = True
                        env_actions[-1]['action']['attempts'] = attempts
                    else:
                        prev_vp[i] = front_vp
                        if self.config.MODEL.consume_ghost:
                            gmap.delete_ghost(ghost_vp)
                            if self.use_GAH:
                                self.value_gmaps[i].delete_ghost(ghost_vp)
                            for member_gmaps in self.ens_gmaps:
                                member_gmaps[i].delete_ghost(ghost_vp)


            outputs = self.envs.step(env_actions)
            observations, _, dones, infos = [list(x) for x in zip(*outputs)]

            if motion_reselection:
                for i, (env_action, info) in enumerate(zip(env_actions, infos)):
                    if env_action['action']['act'] != 4:
                        continue
                    graphs = [self.gmaps[i]]
                    if self.use_GAH:
                        graphs.append(self.value_gmaps[i])
                    prev_vp[i] = commit_attempts(
                        graphs, info['reselection'],
                        consume_ghost=self.config.MODEL.consume_ghost,
                    )

            # calculate metric
            if mode == 'eval':
                curr_eps = self.envs.current_episodes()
                for i in range(self.envs.num_envs):
                    if not dones[i]:
                        continue
                    info = infos[i]
                    ep_id = curr_eps[i].episode_id
                    gt_path = np.array(self.gt_data[str(ep_id)]['locations']).astype(np.float)
                    pred_path = np.array(info['position']['position'])
                    distances = np.array(info['position']['distance'])
                    metric = {}
                    metric['steps_taken'] = info['steps_taken']
                    metric['distance_to_goal'] = distances[-1]
                    metric['success'] = 1. if distances[-1] <= 3. else 0.
                    metric['oracle_success'] = 1. if (distances <= 3.).any() else 0.
                    metric['path_length'] = float(np.linalg.norm(pred_path[1:] - pred_path[:-1],axis=1).sum())
                    metric['collisions'] = info['collisions']['count'] / len(pred_path)
                    gt_length = distances[0]
                    metric['spl'] = metric['success'] * gt_length / max(gt_length, metric['path_length'])
                    dtw_distance = fastdtw(pred_path, gt_path, dist=NDTW.euclidean_distance)[0]
                    metric['ndtw'] = np.exp(-dtw_distance / (len(gt_path) * 3.))
                    metric['sdtw'] = metric['ndtw'] * metric['success']
                    metric['ghost_cnt'] = self.gmaps[i].ghost_cnt

                    metric['direction_words'] = count_direction_words(curr_eps[i].instruction.instruction_text)
                    metric['number_words'] = count_number_words(curr_eps[i].instruction.instruction_text)
                    metric['noun_words'] = count_noun_words(curr_eps[i].instruction.instruction_text)
                    metric['words_length'] = count_instruction_length(curr_eps[i].instruction.instruction_text)
                    
                    metric['ep_fpg'] = sum(ep_fpg[i])/len(ep_fpg[i])
                    metric['ep_fpl'] = sum(ep_fpl[i])/len(ep_fpl[i])
                    metric['ep_gel'] = sum(ep_gel[i])/len(ep_gel[i])
                    metric['ep_fweight'] = sum(ep_fweight[i])/len(ep_fweight[i])
                    self.stat_eps[ep_id] = metric
                    if diag_steps is not None:
                        os.makedirs(diag_dir, exist_ok=True)
                        with open(os.path.join(
                            diag_dir, f'diag_r{self.local_rank}_w{self.world_size}.jsonl'
                        ), 'a') as handle:
                            handle.write(json.dumps({
                                'ep_id': str(ep_id),
                                'metric': {k: float(v) for k, v in metric.items()},
                                'final_pos': [float(x) for x in pred_path[-1]],
                                'steps': diag_steps[i],
                            }) + '\n')
                    if self.pbar is not None:
                        self.pbar.update()

            # record path
            if mode == 'infer':
                curr_eps = self.envs.current_episodes()
                for i in range(self.envs.num_envs):
                    if not dones[i]:
                        continue
                    info = infos[i]
                    ep_id = curr_eps[i].episode_id
                    self.path_eps[ep_id] = [
                        {
                            'position': info['position_infer']['position'][0],
                            'heading': info['position_infer']['heading'][0],
                            'stop': False
                        }
                    ]
                    for p, h in zip(info['position_infer']['position'][1:], info['position_infer']['heading'][1:]):
                        if p != self.path_eps[ep_id][-1]['position']:
                            self.path_eps[ep_id].append({
                                'position': p,
                                'heading': h,
                                'stop': False
                            })
                    self.path_eps[ep_id] = self.path_eps[ep_id][:500]
                    self.path_eps[ep_id][-1]['stop'] = True
                    self.pbar.update()

            # pause env
            if sum(dones) > 0:
                for i in reversed(list(range(self.envs.num_envs))):
                    if dones[i]:
                        not_done_index.pop(i)
                        self.envs.pause_at(i)
                        observations.pop(i)
                        # graph stop
                        if self.use_GAH :
                            self.value_gmaps.pop(i)
                        self.gmaps.pop(i)
                        for member_gmaps in self.ens_gmaps:
                            member_gmaps.pop(i)
                        if diag_steps is not None:
                            diag_steps.pop(i)
                        veto_counts.pop(i)
                        prev_vp.pop(i)
                        stop_margin_histories.pop(i)

            if self.envs.num_envs == 0:
                break

            # obs for next step
            observations = extract_instruction_tokens(observations,self.config.TASK_CONFIG.TASK.INSTRUCTION_SENSOR_UUID)
            batch = batch_obs(observations, self.device)
            batch = apply_obs_transforms_batch(batch, self.obs_transforms)

        if mode == 'train':
            loss = ml_weight * loss / total_actions
            self.loss += loss
            self.logs['IL_loss'].append(loss.item())
            if self._teacher_geodesic_cache is not None:
                self.logs['teacher_geodesic_cache_hits'].append(
                    self._teacher_geodesic_cache.hits
                )
                self.logs['teacher_geodesic_cache_misses'].append(
                    self._teacher_geodesic_cache.misses
                )
