from copy import deepcopy
import numpy as np
import time
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from gym import Space
from habitat import Config
from habitat_baselines.common.baseline_registry import baseline_registry
from habitat_baselines.rl.models.rnn_state_encoder import (
    build_rnn_state_encoder,
)
from habitat_baselines.rl.ppo.policy import Net

from vlnce_baselines.models.stbooster.stbooster_init import get_vlnbert_models
from vlnce_baselines.common.aux_losses import AuxLosses
from vlnce_baselines.models.encoders.instruction_encoder import (
    InstructionEncoder,
)
from vlnce_baselines.models.encoders.resnet_encoders import (
    TorchVisionResNet50,
    VlnResnetDepthEncoder,
    CLIPEncoder,
    CLIPEncoderB16,
)
import random
from skimage import measure
from vlnce_baselines.models.policy import ILPolicy
from scipy.ndimage import gaussian_filter
from vlnce_baselines.waypoint_pred.TRM_net import BinaryDistPredictor_TRM
from vlnce_baselines.waypoint_pred.utils import nms
from vlnce_baselines.waypoint_pred.occupancy import (
    build_safe_occupancy_mask,
    fuse_occupancy_mask,
    normalize_probability_rows,
)
from vlnce_baselines.waypoint_pred.augmentation_geometry import (
    sector_samples_to_waypoint_bins,
)
from vlnce_baselines.models.utils import (
    angle_feature_with_ele, dir_angle_feature_with_ele, angle_feature_torch, length2mask)
import math


def _gah_waypoint_mode():
    mode = os.environ.get('ST_GAH_WAYPOINT_MODE', 'additive').strip().lower()
    if mode not in ('additive', 'legacy_softmax', 'normalized_mix',
                    'bounded_prior', 'agreement_gate'):
        raise ValueError(
            'ST_GAH_WAYPOINT_MODE must be additive, legacy_softmax, '
            'normalized_mix, bounded_prior, or agreement_gate'
        )
    return mode


def _fuse_gah_waypoint_maps(value_map, knowledge_map, weight, mode):
    if mode == 'legacy_softmax':
        # Match the original author implementation exactly.
        return weight*value_map + (1.-weight)*knowledge_map
    if mode == 'normalized_mix':
        # Align the two heatmaps' mass before mixing them. The original GAH
        # path map peaks near 10, while the waypoint prior sums to one.
        alpha = float(weight)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError('normalized_mix requires GAH_WEIGHT in [0, 1]')
        prior = knowledge_map.clamp_min(0)
        prior = prior / prior.sum(dim=(1, 2), keepdim=True).clamp_min(1e-12)
        guidance = value_map.clamp_min(0)
        guidance_mass = guidance.sum(dim=(1, 2), keepdim=True)
        guidance = torch.where(
            guidance_mass > 0,
            guidance / guidance_mass.clamp_min(1e-12),
            prior,
        )
        return (1.0 - alpha)*prior + alpha*guidance
    if mode == 'bounded_prior':
        # GAH can boost an already plausible waypoint by at most 1 + strength.
        # Its raw scale therefore cannot suppress the visual/depth prior.
        strength = float(weight)
        if not 0.0 <= strength < float('inf'):
            raise ValueError('bounded_prior requires finite GAH_WEIGHT >= 0')
        guidance = value_map.clamp_min(0)
        guidance = guidance / guidance.amax(
            dim=(1, 2), keepdim=True
        ).clamp_min(1e-12)
        return knowledge_map.clamp_min(0) * (1.0 + strength*guidance)
    if mode == 'agreement_gate':
        # The GAH top-three map has fixed-height Gaussian peaks, so its
        # amplitude is not a confidence score. Only boost cells when GAH
        # concentrates on places the visual/depth predictor also considers
        # plausible. Uniform visual priors carry no agreement evidence.
        strength = float(weight)
        threshold = float(os.environ.get('ST_GAH_AGREEMENT_MIN', '0.5'))
        if not 0.0 <= strength < float('inf'):
            raise ValueError('agreement_gate requires finite GAH_WEIGHT >= 0')
        if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError('ST_GAH_AGREEMENT_MIN must be finite and in [0, 1]')
        prior = torch.where(torch.isfinite(knowledge_map), knowledge_map,
                            torch.zeros_like(knowledge_map)).clamp_min(0)
        guidance = torch.where(torch.isfinite(value_map), value_map,
                               torch.zeros_like(value_map)).clamp_min(0)
        prior_mass = prior.sum(dim=(1, 2), keepdim=True)
        uniform = torch.full_like(prior, 1.0 / (prior.shape[1]*prior.shape[2]))
        prior = torch.where(prior_mass > 1e-12,
                            prior / prior_mass.clamp_min(1e-12), uniform)
        guidance_mass = guidance.sum(dim=(1, 2), keepdim=True)
        guidance_probability = guidance / guidance_mass.clamp_min(1e-12)
        uniform_score = 1.0 / (prior.shape[1]*prior.shape[2])
        expected_prior = (prior*guidance_probability).sum(
            dim=(1, 2), keepdim=True)
        peak_prior = prior.amax(dim=(1, 2), keepdim=True)
        agreement = ((expected_prior - uniform_score) /
                     (peak_prior - uniform_score).clamp_min(1e-12)).clamp(0, 1)
        enabled = ((guidance_mass > 0) &
                   (peak_prior > uniform_score + 1e-12) &
                   (agreement >= threshold)).to(prior.dtype)
        peak_guidance = guidance.amax(dim=(1, 2), keepdim=True)
        bounded_guidance = guidance / peak_guidance.clamp_min(1e-12)
        return prior * (1.0 + strength*enabled*bounded_guidance)
    return knowledge_map + weight * value_map


def _normalize_gah_waypoint_map(value_map, mode):
    if mode == 'legacy_softmax':
        batch_size, num_angles, num_classes = value_map.shape
        return torch.softmax(
            value_map.reshape(batch_size, num_angles*num_classes), dim=1
        ).reshape(batch_size, num_angles, num_classes)
    batch_x_norm = value_map.clamp_min(0)
    return batch_x_norm / batch_x_norm.sum(
        dim=(1, 2), keepdim=True
    ).clamp_min(1e-12)


@baseline_registry.register_policy
class PolicyViewSelectionST(ILPolicy):
    def __init__(
        self,
        observation_space: Space,
        action_space: Space,
        model_config: Config,
    ):
        super().__init__(
            BEV(
                observation_space=observation_space,
                model_config=model_config,
                num_actions=action_space.n,
            ),
            action_space.n,
        )

    @classmethod
    def from_config(
        cls, config: Config, observation_space: Space, action_space: Space
    ):
        config.defrost()
        config.MODEL.TORCH_GPU_ID = config.TORCH_GPU_ID
        config.freeze()

        return cls(
            observation_space=observation_space,
            action_space=action_space,
            model_config=config.MODEL,
        )

class Critic(nn.Module):
    def __init__(self, drop_ratio):
        super(Critic, self).__init__()
        self.state2value = nn.Sequential(
            nn.Linear(768, 512),
            nn.ReLU(),
            nn.Dropout(drop_ratio),
            nn.Linear(512, 1),
        )

    def forward(self, state):
        return self.state2value(state).squeeze()

class BEV(Net):
    def __init__(
        self, observation_space: Space, model_config: Config, num_actions,
    ):
        super().__init__()

        device = (
            torch.device("cuda", model_config.TORCH_GPU_ID)
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        self.device = device

        print('\nInitalizing the bert model ...')
        self.vln_bert = get_vlnbert_models(config=model_config)
        # if model_config.task_type == 'r2r':
        #     self.rgb_projection = nn.Linear(2048, 768)
        # elif model_config.task_type == 'rxr':
        #     self.rgb_projection = nn.Linear(2048, 512)
        # self.rgb_projection = nn.Linear(2048, 768) # for vit 768 compability
        # if model_config.task_type == 'r2r':
        #     self.rgb_projection = nn.Linear(512, 768)
        # else:
        #     self.rgb_projection = None
        self.drop_env = nn.Dropout(p=0.4)

        # self.pos_encoder = nn.Sequential(
        #     nn.Linear(6, 768),
        #     nn.LayerNorm(768, eps=1e-12)
        # )
        # self.hist_mlp = nn.Sequential(
        #     nn.Linear(768, 768),
        #     nn.ReLU(),
        #     nn.Linear(768, 768)
        # )

        # Init the depth encoder
        assert model_config.DEPTH_ENCODER.cnn_type in [
            "VlnResnetDepthEncoder"
        ], "DEPTH_ENCODER.cnn_type must be VlnResnetDepthEncoder"
        self.depth_encoder = VlnResnetDepthEncoder(
            observation_space,
            output_size=model_config.DEPTH_ENCODER.output_size,
            checkpoint=model_config.DEPTH_ENCODER.ddppo_checkpoint,
            backbone=model_config.DEPTH_ENCODER.backbone,
            spatial_output=model_config.spatial_output,
        )
        self.space_pool_depth = nn.Sequential(nn.AdaptiveAvgPool2d((1,1)), nn.Flatten(start_dim=2))
        self.grid_pool_depth = nn.Sequential(nn.AdaptiveAvgPool2d((14,14)), nn.Flatten(start_dim=1))

        self.rgb_encoder = CLIPEncoderB16(self.device)
        self.space_pool_rgb = nn.Sequential(nn.AdaptiveAvgPool2d((1,1)), nn.Flatten(start_dim=2))
    
        self.pano_img_idxes = np.arange(0, 12, dtype=np.int64)                          # counter-clockwise
        pano_angle_rad_c = (1-self.pano_img_idxes/12) * 2 * math.pi                     # clockwise  array([360, 330, 300, 270, 240, 210, 180, 150, 120,  90,  60, 30])
        self.pano_angle_fts = angle_feature_torch(torch.from_numpy(pano_angle_rad_c))   # clockwise

    @property  # trivial argument, just for init with habitat
    def output_size(self):
        return 1

    @property
    def is_blind(self):
        return self.rgb_encoder.is_blind or self.depth_encoder.is_blind

    @property
    def num_recurrent_layers(self):
        return 1


    def get_heatmap(self, ang_id, dis_id):
        #获得热图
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



    def forward(self, mode=None, 
                txt_ids=None, txt_masks=None, txt_embeds=None, 
                waypoint_predictor=None, observations=None, in_train=True,
                rgb_fts=None, dep_fts=None, loc_fts=None, 
                nav_types=None, view_lens=None,
                gmap_vp_ids=None, gmap_step_ids=None,
                gmap_img_fts=None, gmap_pos_fts=None, 
                gmap_masks=None, gmap_visited_masks=None, gmap_pair_dists=None,
                bev_fts=None, bev_pos_fts=None,
                bev_masks=None, bev_nav_masks=None, 
                bev_cand_idxs=None, bev_cand_vpids=None, 
                batch_gmap_vp=None, batch_bev_path_idxs=None, batch_node_num=None, batch_bev_path_vpids=None, gmaps=None, batch_cur_vp=None,
                update_graph=None, use_value_map=None, bev_sems=None, bev_sem_masks=None, batch_bev_cand_detail_idxs=None, 
                value_map=None, knowledge_map=None, weight=None):

        if mode == 'language':
            encoded_sentence = self.vln_bert.forward_txt(
                txt_ids, txt_masks,
            )
            return encoded_sentence

        elif mode == 'waypoint':
            # batch_size = observations['instruction'].size(0)
            batch_size = observations['rgb'].shape[0]
            ''' encoding rgb/depth at all directions ----------------------------- '''
            NUM_ANGLES = 120    # 120 angles 3 degrees each
            NUM_IMGS = 12
            NUM_CLASSES = 12    # 12 distances at each sector
            depth_batch = torch.zeros_like(observations['depth']).repeat(NUM_IMGS, 1, 1, 1)
            rgb_batch = torch.zeros_like(observations['rgb']).repeat(NUM_IMGS, 1, 1, 1)

            # reverse the order of input images to clockwise
            # because waypoint predictor takes clockwise inputs
            a_count = 0
            for i, (k, v) in enumerate(observations.items()):
                if 'depth' in k:  # You might need to double check the keys order
                    for bi in range(v.size(0)):
                        ra_count = (NUM_IMGS - a_count) % NUM_IMGS
                        depth_batch[ra_count + bi*NUM_IMGS] = v[bi]
                        rgb_batch[ra_count + bi*NUM_IMGS] = observations[k.replace('depth','rgb')][bi]
                    a_count += 1
            obs_view12 = {}
            obs_view12['depth'] = depth_batch
            obs_view12['rgb'] = rgb_batch
            depth_embeds = self.depth_encoder(obs_view12)     
            depth_grid_embeds = self.grid_pool_depth(depth_batch.permute(0, 3, 1, 2))
            rgb_embeds, rgb_grid_embeds = self.rgb_encoder(obs_view12)      

            ''' waypoint prediction ----------------------------- '''
            waypoint_heatmap_logits = waypoint_predictor(rgb_embeds, depth_embeds)

            # reverse the order of images back to counter-clockwise
            rgb_embeds_reshape = rgb_embeds.reshape(batch_size, NUM_IMGS, 512, 1, 1)
            rgb_feats = torch.cat(
                [rgb_embeds_reshape[:,0:1,:], torch.flip(rgb_embeds_reshape[:,1:,:], [1])], dim=1
            )

            depth_embeds_reshape = depth_embeds.reshape(batch_size, NUM_IMGS, 128, 4, 4)
            depth_feats = torch.cat(
                [depth_embeds_reshape[:,0:1,:], torch.flip(depth_embeds_reshape[:,1:,:], [1])], dim=1
            )

            # grid feats stay clockwise
            rgb_grid_feats = rgb_grid_embeds.reshape(batch_size, NUM_IMGS, 196, 768)
            depth_grid_feats = depth_grid_embeds.reshape(batch_size, NUM_IMGS, 196, 1)

            # from heatmap to points
            batch_x_norm = torch.softmax(
                waypoint_heatmap_logits.reshape(batch_size, NUM_ANGLES*NUM_CLASSES), dim=1
            )
            batch_x_norm = batch_x_norm.reshape(batch_size, NUM_ANGLES, NUM_CLASSES)
            batch_x_norm_wrap = torch.cat((
                batch_x_norm[:,-1:,:], 
                batch_x_norm, 
                batch_x_norm[:,:1,:]), 
                dim=1)
            batch_output_map = nms(
                batch_x_norm_wrap.unsqueeze(1), 
                max_predictions=5,
                sigma=(7.0,5.0))

            # predicted waypoints before sampling
            batch_output_map = batch_output_map.squeeze(1)[:,1:-1,:]

            if in_train:
                # Waypoint augmentation
                # parts of heatmap for sampling (fix offset first)
                HEATMAP_OFFSET = 5
                batch_way_heats_regional = torch.cat(
                    (waypoint_heatmap_logits[:,-HEATMAP_OFFSET:,:], 
                    waypoint_heatmap_logits[:,:-HEATMAP_OFFSET,:],
                ), dim=1)
                batch_way_heats_regional = batch_way_heats_regional.reshape(batch_size, 12, 10, 12)
                batch_sample_angle_idxes = []
                batch_sample_distance_idxes = []
                # batch_way_log_prob = []
                for j in range(batch_size):
                    # angle indexes with candidates
                    angle_idxes = batch_output_map[j].nonzero()[:, 0]
                    # clockwise image indexes (same as batch_x_norm)
                    img_idxes = ((angle_idxes.cpu().numpy()+5) // 10)
                    img_idxes[img_idxes==12] = 0
                    # # candidate waypoint states
                    # way_feats_regional = way_feats[j][img_idxes]
                    # heatmap regions for sampling
                    way_heats_regional = batch_way_heats_regional[j][img_idxes].view(img_idxes.size, -1)
                    way_heats_probs = F.softmax(way_heats_regional, 1)
                    probs_c = torch.distributions.Categorical(way_heats_probs)
                    way_heats_act = probs_c.sample().detach()
                    sample_angle_idxes = []
                    sample_distance_idxes = []
                    if os.environ.get('ST_FIX_WAYPOINT_AUG', '0') == '1':
                        sampled_angles, sampled_distances = sector_samples_to_waypoint_bins(
                            img_idxes, way_heats_act,
                        )
                        sample_angle_idxes = sampled_angles.cpu().tolist()
                        sample_distance_idxes = sampled_distances.cpu().tolist()
                    else:
                        for k, way_act in enumerate(way_heats_act):
                            if img_idxes[k] != 0:
                                angle_pointer = (img_idxes[k] - 1) * 10 + 5
                            else:
                                angle_pointer = 0
                            sample_angle_idxes.append(way_act//12+angle_pointer)
                            sample_distance_idxes.append(way_act%12)
                    batch_sample_angle_idxes.append(sample_angle_idxes)
                    batch_sample_distance_idxes.append(sample_distance_idxes)
            
            rgb_feats = self.space_pool_rgb(rgb_feats)          # B x 12 x 512
            depth_feats = self.space_pool_depth(depth_feats)    # B x 12 x 128

            # for cand
            cand_rgb = []
            cand_depth = []
            cand_angle_fts = []
            cand_img_idxes = []
            cand_angles = []
            cand_distances = []
            for j in range(batch_size):
                if in_train:
                    angle_idxes = torch.tensor(batch_sample_angle_idxes[j])
                    distance_idxes = torch.tensor(batch_sample_distance_idxes[j])
                else:
                    angle_idxes = batch_output_map[j].nonzero()[:, 0]
                    distance_idxes = batch_output_map[j].nonzero()[:, 1]
                # for angle & distance
                angle_rad_c = angle_idxes.cpu().float()/120*2*math.pi       # clockwise
                angle_rad_cc = 2*math.pi-angle_idxes.float()/120*2*math.pi  # counter-clockwise
                cand_angle_fts.append( angle_feature_torch(angle_rad_c) )
                cand_angles.append(angle_rad_cc.tolist())
                cand_distances.append( ((distance_idxes + 1)*0.25).tolist() )
                # for img idxes
                img_idxes = 12 - (angle_idxes.cpu().numpy()+5) // 10        # counter-clockwise
                img_idxes[img_idxes==12] = 0
                cand_img_idxes.append(img_idxes)
                # for rgb & depth
                cand_rgb.append(rgb_feats[j, img_idxes, ...])
                cand_depth.append(depth_feats[j, img_idxes, ...])
            
            # for pano
            pano_rgb = rgb_feats                            # B x 12 x 512
            pano_depth = depth_feats                        # B x 12 x 128
            pano_angle_fts = deepcopy(self.pano_angle_fts)  # 12 x 4
            pano_img_idxes = deepcopy(self.pano_img_idxes)  # 12

            # cand_angle_fts 顺时针
            # cand_angles 逆时针
            outputs = {
                'cand_rgb': cand_rgb,               # [K x 512]     
                'cand_depth': cand_depth,           # [K x 128]     
                'cand_angle_fts': cand_angle_fts,   # [K x 4]       
                'cand_img_idxes': cand_img_idxes,   # [K]           
                'cand_angles': cand_angles,         # [K]           
                'cand_distances': cand_distances,   # [K]

                'pano_rgb': pano_rgb,                   # B x 12 x 512          
                'pano_depth': pano_depth,               # B x 12 x 128          
                'pano_rgb_grid': rgb_grid_feats,        # B x 12 x 196 x 768    
                'pano_depth_grid': depth_grid_feats,    # B x 12 x 128 x 1      
                'pano_angle_fts': pano_angle_fts,       # 12 x 4                    
                'pano_img_idxes': pano_img_idxes,       # 12                    
            }
            
            return outputs

        
        elif mode == 'value_map':
            # batch_size = observations['instruction'].size(0)
            batch_size = observations['rgb'].shape[0]
            ''' encoding rgb/depth at all directions ----------------------------- '''
            NUM_ANGLES = 120    # 120 angles 3 degrees each
            NUM_IMGS = 12
            NUM_CLASSES = 12    # 12 distances at each sector
            depth_batch = torch.zeros_like(observations['depth']).repeat(NUM_IMGS, 1, 1, 1)
            rgb_batch = torch.zeros_like(observations['rgb']).repeat(NUM_IMGS, 1, 1, 1)

            # reverse the order of input images to clockwise
            # because waypoint predictor takes clockwise inputs
            a_count = 0
            for i, (k, v) in enumerate(observations.items()):
                if 'depth' in k:  # You might need to double check the keys order
                    for bi in range(v.size(0)):
                        ra_count = (NUM_IMGS - a_count) % NUM_IMGS
                        depth_batch[ra_count + bi*NUM_IMGS] = v[bi]
                        rgb_batch[ra_count + bi*NUM_IMGS] = observations[k.replace('depth','rgb')][bi]
                    a_count += 1
            obs_view12 = {}
            obs_view12['depth'] = depth_batch
            obs_view12['rgb'] = rgb_batch
            depth_embeds = self.depth_encoder(obs_view12)     
            depth_grid_embeds = self.grid_pool_depth(depth_batch.permute(0, 3, 1, 2))
            rgb_embeds, rgb_grid_embeds = self.rgb_encoder(obs_view12)      

            ''' waypoint prediction ----------------------------- '''
            #waypoint_heatmap_logits = waypoint_predictor(rgb_embeds, depth_embeds)
            # The waypoint map is already a probability distribution. GAH is
            # a small additive guidance term, as in P + delta * H.
            gah_waypoint_mode = _gah_waypoint_mode()
            value_map = _fuse_gah_waypoint_maps(
                value_map, knowledge_map, weight, gah_waypoint_mode
            )
            # reverse the order of images back to counter-clockwise
            rgb_embeds_reshape = rgb_embeds.reshape(batch_size, NUM_IMGS, 512, 1, 1)
            rgb_feats = torch.cat(
                [rgb_embeds_reshape[:,0:1,:], torch.flip(rgb_embeds_reshape[:,1:,:], [1])], dim=1
            )

            depth_embeds_reshape = depth_embeds.reshape(batch_size, NUM_IMGS, 128, 4, 4)
            depth_feats = torch.cat(
                [depth_embeds_reshape[:,0:1,:], torch.flip(depth_embeds_reshape[:,1:,:], [1])], dim=1
            )

            # grid feats stay clockwise
            rgb_grid_feats = rgb_grid_embeds.reshape(batch_size, NUM_IMGS, 196, 768)
            depth_grid_feats = depth_grid_embeds.reshape(batch_size, NUM_IMGS, 196, 1)

            # from heatmap to points
            batch_x_norm = _normalize_gah_waypoint_map(
                value_map, gah_waypoint_mode
            )
            if os.environ.get('ST_OCC_WAYPOINT', '0') == '1':
                sensor_keys = ['st_occ_{}'.format(index) for index in range(4)]
                missing = [key for key in sensor_keys if key not in observations]
                if missing:
                    raise KeyError('Occupancy depth observations missing: {}'.format(missing))
                safe_mask = build_safe_occupancy_mask(
                    [observations[key] for key in sensor_keys],
                )
                batch_x_norm = fuse_occupancy_mask(
                    batch_x_norm,
                    safe_mask,
                    delta=float(os.environ.get('ST_OCC_DELTA', '1e-5')),
                )
            batch_x_norm_wrap = torch.cat((
                batch_x_norm[:,-1:,:], 
                batch_x_norm, 
                batch_x_norm[:,:1,:]), 
                dim=1)
            batch_output_map = nms(
                batch_x_norm_wrap.unsqueeze(1), 
                max_predictions=5,
                sigma=(7.0,5.0))

            # predicted waypoints before sampling
            batch_output_map = batch_output_map.squeeze(1)[:,1:-1,:]

            if in_train:
                # Waypoint augmentation
                # parts of heatmap for sampling (fix offset first)
                HEATMAP_OFFSET = 5
                batch_way_heats_regional = torch.cat(
                    (batch_x_norm[:,-HEATMAP_OFFSET:,:], 
                    batch_x_norm[:,:-HEATMAP_OFFSET,:],
                ), dim=1)
                batch_way_heats_regional = batch_way_heats_regional.reshape(batch_size, 12, 10, 12)
                batch_sample_angle_idxes = []
                batch_sample_distance_idxes = []
                # batch_way_log_prob = []
                for j in range(batch_size):
                    # angle indexes with candidates
                    angle_idxes = batch_output_map[j].nonzero()[:, 0]
                    # clockwise image indexes (same as batch_x_norm)
                    img_idxes = ((angle_idxes.cpu().numpy()+5) // 10)
                    img_idxes[img_idxes==12] = 0
                    # # candidate waypoint states
                    # way_feats_regional = way_feats[j][img_idxes]
                    # heatmap regions for sampling
                    way_heats_regional = batch_way_heats_regional[j][img_idxes].view(img_idxes.size, -1)
                    way_heats_probs = normalize_probability_rows(way_heats_regional)
                    probs_c = torch.distributions.Categorical(way_heats_probs)
                    way_heats_act = probs_c.sample().detach()
                    sample_angle_idxes = []
                    sample_distance_idxes = []
                    if os.environ.get('ST_FIX_WAYPOINT_AUG', '0') == '1':
                        sampled_angles, sampled_distances = sector_samples_to_waypoint_bins(
                            img_idxes, way_heats_act,
                        )
                        sample_angle_idxes = sampled_angles.cpu().tolist()
                        sample_distance_idxes = sampled_distances.cpu().tolist()
                    else:
                        for k, way_act in enumerate(way_heats_act):
                            if img_idxes[k] != 0:
                                angle_pointer = (img_idxes[k] - 1) * 10 + 5
                            else:
                                angle_pointer = 0
                            sample_angle_idxes.append(way_act//12+angle_pointer)
                            sample_distance_idxes.append(way_act%12)
                    batch_sample_angle_idxes.append(sample_angle_idxes)
                    batch_sample_distance_idxes.append(sample_distance_idxes)
            
            rgb_feats = self.space_pool_rgb(rgb_feats)          # B x 12 x 512
            depth_feats = self.space_pool_depth(depth_feats)    # B x 12 x 128

            # for cand
            cand_rgb = []
            cand_depth = []
            cand_angle_fts = []
            cand_img_idxes = []
            cand_angles = []
            cand_distances = []
            for j in range(batch_size):
                if in_train:
                    angle_idxes = torch.tensor(batch_sample_angle_idxes[j])
                    distance_idxes = torch.tensor(batch_sample_distance_idxes[j])
                else:
                    angle_idxes = batch_output_map[j].nonzero()[:, 0]
                    distance_idxes = batch_output_map[j].nonzero()[:, 1]
                # for angle & distance
                angle_rad_c = angle_idxes.cpu().float()/120*2*math.pi       # clockwise
                angle_rad_cc = 2*math.pi-angle_idxes.float()/120*2*math.pi  # counter-clockwise
                cand_angle_fts.append( angle_feature_torch(angle_rad_c) )
                cand_angles.append(angle_rad_cc.tolist())
                cand_distances.append( ((distance_idxes + 1)*0.25).tolist() )
                # for img idxes
                img_idxes = 12 - (angle_idxes.cpu().numpy()+5) // 10        # counter-clockwise
                img_idxes[img_idxes==12] = 0
                cand_img_idxes.append(img_idxes)
                # for rgb & depth
                cand_rgb.append(rgb_feats[j, img_idxes, ...])
                cand_depth.append(depth_feats[j, img_idxes, ...])
            
            # for pano
            pano_rgb = rgb_feats                            # B x 12 x 512
            pano_depth = depth_feats                        # B x 12 x 128
            pano_angle_fts = deepcopy(self.pano_angle_fts)  # 12 x 4
            pano_img_idxes = deepcopy(self.pano_img_idxes)  # 12

            # cand_angle_fts 顺时针
            # cand_angles 逆时针
            outputs = {
                'cand_rgb': cand_rgb,               # [K x 512]     
                'cand_depth': cand_depth,           # [K x 128]     
                'cand_angle_fts': cand_angle_fts,   # [K x 4]       
                'cand_img_idxes': cand_img_idxes,   # [K]           
                'cand_angles': cand_angles,         # [K]           
                'cand_distances': cand_distances,   # [K]

                'pano_rgb': pano_rgb,                   # B x 12 x 512          
                'pano_depth': pano_depth,               # B x 12 x 128          
                'pano_rgb_grid': rgb_grid_feats,        # B x 12 x 196 x 768    
                'pano_depth_grid': depth_grid_feats,    # B x 12 x 128 x 1      
                'pano_angle_fts': pano_angle_fts,       # 12 x 4                    
                'pano_img_idxes': pano_img_idxes,       # 12                    
            }
            
            return outputs


        elif mode == 'random':
            # batch_size = observations['instruction'].size(0)
            batch_size = observations['rgb'].shape[0]
            ''' encoding rgb/depth at all directions ----------------------------- '''
            NUM_ANGLES = 120    # 120 angles 3 degrees each
            NUM_IMGS = 12
            NUM_CLASSES = 12    # 12 distances at each sector
            depth_batch = torch.zeros_like(observations['depth']).repeat(NUM_IMGS, 1, 1, 1)
            rgb_batch = torch.zeros_like(observations['rgb']).repeat(NUM_IMGS, 1, 1, 1)

            # reverse the order of input images to clockwise
            # because waypoint predictor takes clockwise inputs
            a_count = 0
            for i, (k, v) in enumerate(observations.items()):
                if 'depth' in k:  # You might need to double check the keys order
                    for bi in range(v.size(0)):
                        ra_count = (NUM_IMGS - a_count) % NUM_IMGS
                        depth_batch[ra_count + bi*NUM_IMGS] = v[bi]
                        rgb_batch[ra_count + bi*NUM_IMGS] = observations[k.replace('depth','rgb')][bi]
                    a_count += 1
            obs_view12 = {}
            obs_view12['depth'] = depth_batch
            obs_view12['rgb'] = rgb_batch
            depth_embeds = self.depth_encoder(obs_view12)     
            depth_grid_embeds = self.grid_pool_depth(depth_batch.permute(0, 3, 1, 2))
            rgb_embeds, rgb_grid_embeds = self.rgb_encoder(obs_view12)      

            ''' waypoint prediction ----------------------------- '''
            #waypoint_heatmap_logits = waypoint_predictor(rgb_embeds, depth_embeds)
            maps1 = torch.zeros_like(observations["radial_occupancy"]).to(torch.float32)
            max_waypoint_count = 5
            regions_pointids_lists = []
            for k in range(maps1.shape[0]):
                occu = observations["radial_occupancy"][k]
                occu1 = (occu.int() == 0)
                occu_part = occu1[2:].cpu().numpy()

                labeled_matrix = measure.label(occu_part, connectivity=1)
                regions = measure.regionprops(labeled_matrix)
                ang_dis_list = []
                for region in regions:
                    coordinates = region.coords
                    y_cord = coordinates[:, 1]
                    ang_dis = max(y_cord) - min(y_cord)
                    ang_dis_list.append(ang_dis)
                count_ratio = np.array(ang_dis_list)/sum(ang_dis_list)
                region_count = [int(aaa) for aaa in count_ratio*5]
                if sum(region_count) > 5:
                    for k in range(region_count-5):
                        region_count[random.randrange(len(region_count))] -=1
                
                regions_pointids = []
                for k in range(len(regions)):
                    coordinates = regions[k].coords
                    indices = random.sample(list(coordinates[:, 1]), region_count[k])
                    indices.sort()
                    #indices = np.linspace(0, max(coordinates[:, 1]) - 1, num=region_count[k], dtype=int)
                    
                    for indice in indices:
                        dis_ids = np.where(coordinates[:,1]==indice)[0]
                        dis_ids = coordinates[dis_ids][:,0]
                        dis_id = random.randint(0, max(dis_ids)) + 1
                        regions_pointids.append([indice, dis_id])
                #if len(regions_pointids) <= 2:

                regions_pointids_lists.append(regions_pointids)           
            '''
            for j in range(len(regions_pointids)):
                labeled_matrix[regions_pointids[j][1],regions_pointids[j][0]] = -1
            plt.imshow(self.get_heatmap(angle_idxes.cpu().numpy(), distance_idxes.cpu().numpy()), cmap='nipy_spectral')
            plt.colorbar()
            plt.show()
            '''
            
            # reverse the order of images back to counter-clockwise
            rgb_embeds_reshape = rgb_embeds.reshape(batch_size, NUM_IMGS, 512, 1, 1)
            rgb_feats = torch.cat(
                [rgb_embeds_reshape[:,0:1,:], torch.flip(rgb_embeds_reshape[:,1:,:], [1])], dim=1
            )

            depth_embeds_reshape = depth_embeds.reshape(batch_size, NUM_IMGS, 128, 4, 4)
            depth_feats = torch.cat(
                [depth_embeds_reshape[:,0:1,:], torch.flip(depth_embeds_reshape[:,1:,:], [1])], dim=1
            )

            # grid feats stay clockwise
            rgb_grid_feats = rgb_grid_embeds.reshape(batch_size, NUM_IMGS, 196, 768)
            depth_grid_feats = depth_grid_embeds.reshape(batch_size, NUM_IMGS, 196, 1)

           
            
            rgb_feats = self.space_pool_rgb(rgb_feats)          # B x 12 x 512
            depth_feats = self.space_pool_depth(depth_feats)    # B x 12 x 128

            # for cand
            cand_rgb = []
            cand_depth = []
            cand_angle_fts = []
            cand_img_idxes = []
            cand_angles = []
            cand_distances = []
            batch_x_norm = []
            for j in range(batch_size):
                idxes = torch.tensor(regions_pointids_lists[j])
                angle_idxes = idxes[:,0]
                distance_idxes = idxes[:,1]
                #plt.imshow(self.get_heatmap(angle_idxes.cpu().numpy(), distance_idxes.cpu().numpy()), cmap='nipy_spectral')
                ##plt.colorbar()
                #plt.show()
                batch_x_norm_j = torch.from_numpy(self.get_heatmap(angle_idxes.cpu().numpy(), distance_idxes.cpu().numpy())).to(self.device)
                batch_x_norm.append(batch_x_norm_j)
                #angle_idxes = batch_output_map[j].nonzero()[:, 0]
                #distance_idxes = batch_output_map[j].nonzero()[:, 1]
                # for angle & distance
                angle_rad_c = angle_idxes.cpu().float()/120*2*math.pi       # clockwise
                angle_rad_cc = 2*math.pi-angle_idxes.float()/120*2*math.pi  # counter-clockwise
                cand_angle_fts.append( angle_feature_torch(angle_rad_c) )
                cand_angles.append(angle_rad_cc.tolist())
                cand_distances.append( ((distance_idxes + 1)*0.25).tolist() )
                # for img idxes
                img_idxes = 12 - (angle_idxes.cpu().numpy()+5) // 10        # counter-clockwise
                img_idxes[img_idxes==12] = 0
                cand_img_idxes.append(img_idxes)
                # for rgb & depth
                cand_rgb.append(rgb_feats[j, img_idxes, ...])
                cand_depth.append(depth_feats[j, img_idxes, ...])
            batch_x_norm = torch.stack(batch_x_norm)
            # for pano
            pano_rgb = rgb_feats                            # B x 12 x 512
            pano_depth = depth_feats                        # B x 12 x 128
            pano_angle_fts = deepcopy(self.pano_angle_fts)  # 12 x 4
            pano_img_idxes = deepcopy(self.pano_img_idxes)  # 12

            outputs = {
                'cand_rgb': cand_rgb,               # [K x 512]     
                'cand_depth': cand_depth,           # [K x 128]     
                'cand_angle_fts': cand_angle_fts,   # [K x 4]       
                'cand_img_idxes': cand_img_idxes,   # [K]           
                'cand_angles': cand_angles,         # [K]           
                'cand_distances': cand_distances,   # [K]

                'pano_rgb': pano_rgb,                   # B x 12 x 512          
                'pano_depth': pano_depth,               # B x 12 x 128          
                'pano_rgb_grid': rgb_grid_feats,        # B x 12 x 196 x 768    
                'pano_depth_grid': depth_grid_feats,    # B x 12 x 128 x 1      
                'pano_angle_fts': pano_angle_fts,       # 12 x 4                    
                'pano_img_idxes': pano_img_idxes,       # 12    

                'knowledge_map': batch_x_norm                
            }
            
            return outputs



        elif mode == 'panorama':
            rgb_fts = self.drop_env(rgb_fts)
            outs = self.vln_bert.forward_panorama(
                rgb_fts, dep_fts, loc_fts, nav_types, view_lens,
            )
            return outs

        elif mode == 'navigation':
            bev_fts = self.drop_env(bev_fts)
            outs = self.vln_bert.forward_navigation(
                txt_embeds, txt_masks, 
                gmap_vp_ids, gmap_step_ids,
                gmap_img_fts, gmap_pos_fts, 
                gmap_masks, gmap_visited_masks, gmap_pair_dists,
                bev_fts, bev_pos_fts, 
                bev_masks, bev_nav_masks, 
                bev_cand_idxs, bev_cand_vpids,
                gmaps, batch_bev_path_idxs, batch_cur_vp, batch_node_num, batch_gmap_vp, batch_bev_path_vpids,
                update_graph, bev_sem_masks, bev_sems, batch_bev_cand_detail_idxs, use_value_map, 
            )
            return outs

class BertLayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-12):
        """Construct a layernorm module in the TF style (epsilon inside the square root).
        """
        super(BertLayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x):
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.weight * x + self.bias
