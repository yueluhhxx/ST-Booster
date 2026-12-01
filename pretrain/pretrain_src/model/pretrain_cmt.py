from collections import defaultdict
import math
import os
import cv2
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import BertPreTrainedModel
import seaborn as sns
from .vilmodel import BertLayerNorm, BertOnlyMLMHead, GlocalTextPathCMT
from .ops import pad_tensors_wgrad, gen_seq_masks
from .st_utils import bevpos_polar, PointCloud
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.ndimage import gaussian_filter
BEV_DIM = 11#11m*11m
BEV_RES = 1

def build_projector():
    projector = PointCloud(math.radians(90),
                           1,
                           feature_map_height=14,
                           feature_map_width=14,
                           map_dim=BEV_DIM,
                           map_res=BEV_RES,
                           world_shift_origin=torch.FloatTensor([0,0,0]).cuda(),
                           z_clip_threshold=0.5,
                           device=torch.device('cuda'))

    bev_pos = bevpos_polar(BEV_DIM).cuda()
    bev_pos = bev_pos.reshape(BEV_DIM * BEV_DIM, 3)[None, :, :] # 1 x 441 x 3
    return projector, bev_pos

class RegionClassification(nn.Module):
    " for MRC(-kl)"
    def __init__(self, hidden_size, label_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(hidden_size, hidden_size),
                                 nn.ReLU(),
                                 BertLayerNorm(hidden_size, eps=1e-12),
                                 nn.Linear(hidden_size, label_dim))

    def forward(self, input_):
        output = self.net(input_)
        return output

class ClsPrediction(nn.Module):
    def __init__(self, hidden_size, input_size=None):
        super().__init__()
        if input_size is None:
            input_size = hidden_size
        self.net = nn.Sequential(nn.Linear(input_size, hidden_size),
                                 nn.ReLU(),
                                 BertLayerNorm(hidden_size, eps=1e-12),
                                 nn.Linear(hidden_size, 1))

    def forward(self, x):
        return self.net(x)

class MulClsPrediction(nn.Module):
    def __init__(self, hidden_size, input_size=None):
        super().__init__()
        if input_size is None:
            input_size = hidden_size
        self.net = nn.Sequential(nn.Linear(input_size, hidden_size),
                                 nn.ReLU(),
                                 BertLayerNorm(hidden_size, eps=1e-12),
                                 nn.Linear(hidden_size, 40))

    def forward(self, x):
        return self.net(x)

class GlocalTextPathCMTPreTraining(BertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)

        self.config = config
        self.bert = GlocalTextPathCMT(config)
        self.drop_env = nn.Dropout(config.feat_dropout)

        if 'mlm' in config.pretrain_tasks:
            self.mlm_head = BertOnlyMLMHead(self.config)
        if 'mrc' in config.pretrain_tasks:
            self.image_classifier = RegionClassification(self.config.hidden_size, self.config.image_prob_size)
            if self.config.obj_prob_size > 0 and self.config.obj_prob_size != self.config.image_prob_size:
                self.obj_classifier = RegionClassification(self.config.hidden_size, self.config.obj_prob_size)
            else:
                self.obj_classifier = None
        if 'sap' in config.pretrain_tasks:#Single-step action prediction
            self.global_sap_head = ClsPrediction(self.config.hidden_size)#for global graph
            self.local_sap_head = ClsPrediction(self.config.hidden_size)#for local grid
            self.sap_fuse_linear = ClsPrediction(self.config.hidden_size, input_size=self.config.hidden_size*2)
        if 'og' in config.pretrain_tasks:
            self.og_head = ClsPrediction(self.config.hidden_size)
        if 'map' in config.pretrain_tasks:
            self.local_map_head = RegionClassification(self.config.hidden_size, 25)#for local grid
        if 'sem' in config.pretrain_tasks or 'masksem' in config.pretrain_tasks:
            self.local_sem_head = MulClsPrediction(self.config.hidden_size)
            self.sem_pred_token = 'cattn'

        self.init_weights()
        self.tie_weights()
        self.projector, self.bev_pos_fts = build_projector()
        self.reuse_last_bev = os.environ.get('STBOOSTER_REUSE_LAST_BEV') == '1'

    def drop_feats(self, batch):
        for ft_name in ['traj_view_img_fts', 'bev_fts']:
            if ft_name in batch:
                batch[ft_name] = self.drop_env(batch[ft_name])
        return batch


    def tie_weights(self):
        if 'mlm' in self.config.pretrain_tasks:
            self._tie_or_clone_weights(self.mlm_head.predictions.decoder,
                self.bert.embeddings.word_embeddings)

    def plt_pc(self, pc):
        # 创建一个新的图像
        fig = plt.figure()

        # 创建一个3D绘图区域
        ax = fig.add_subplot(111, projection='3d')
        
        # 绘制点云
        ax.scatter(pc[:, 0], pc[:, 1], pc[:, 2])
        
        # 设置标签
        ax.set_xlabel('X Label')
        ax.set_ylabel('Y Label')
        ax.set_zlabel('Z Label')
        
        # 显示图像
        plt.show()

    def lift_splat(self, batch):
        rgbs = batch.pop('rgbs').float()#bs*views*14*14*768
        depths = batch.pop('depths')#bs*views*1*14*14
        T_c2w = batch.pop('T_c2w')
        T_w2c = batch.pop('T_w2c')
        S_w2c = batch.pop('S_w2c')
        bev_gpos_fts = batch.pop('bev_gpos_fts')
        #sems = batch.pop('sems')
        bs = rgbs.shape[0]

        # lift
        depths_var = (depths * 10).reshape(-1, 1, 14, 14)   # bs*views, 1, 14, 14, views = 12
        pc, pc_mask = self.projector.forward(depths_var, T_c2w.reshape(-1, 4, 4))
        pc = pc.reshape(bs, -1, 3)          # B, N, 3   N=14*14*12
        pc_mask = pc_mask.reshape(bs, -1)   # B, N
        pc_feat = rgbs.reshape(bs, -1, 768) # B, N, 768
        #pc_sem = sems.reshape(bs, -1, 40)   # B, N, 40
        #self.plt_pc(pc[0].cpu().numpy())

        # splat
        pc = pc - S_w2c
        ones = torch.ones((*pc.shape[:2], 1), device=pc.device, dtype=pc.dtype)
        pc1 = torch.cat([pc, ones], dim=-1)                         # bs, N, 4
        pc1 = torch.matmul(pc1, T_w2c.squeeze(1).transpose(1, 2))   # bs, N, 4
        pc = pc1[:, :, :3]  
        #self.plt_pc(pc[0].cpu().numpy())                                        # bs, N, 3

        viz = False
        bev_fts, bev_masks = self.projector.project_bev(pc, pc_mask, pc_feat)
        #my_bev_fts, my_bev_masks= self.projector.project_bev(pc, pc_mask, pc_feat)
        #bev_fts bs*11*11*768; bev_masks bs*11*11
        bev_masks = torch.ones_like(bev_masks)
        bev_fts = bev_fts.reshape(bs, -1, 768)
        bev_masks = bev_masks.reshape(bs, -1)
        bev_pos_fts = self.bev_pos_fts.expand(bs, -1, -1)
        bev_pos_fts = torch.cat([bev_gpos_fts.expand(-1, BEV_DIM*BEV_DIM, -1), bev_pos_fts], dim=-1)
        batch.update({
            'bev_fts': bev_fts,
            'bev_masks': bev_masks,
            'bev_pos_fts': bev_pos_fts,
        })

        return batch


    def lift_path_splat(self, batch):
        rgbses = batch.pop('rgbses').float()#(bs*lens)*views*(14*14)*768
        depthses = batch.pop('depthses')#bs*lens*views*1*14*14
        T_c2ws = batch.pop('T_c2ws')
        T_w2cs = batch.pop('T_w2cs')
        S_w2cs = batch.pop('S_w2cs')
        bev_gpos_ftses = batch.pop('bev_gpos_ftses')
        #sems = batch.pop('sems')
        bs = rgbses.shape[0]

        # lift
        depths_var = (depthses * 10).reshape(-1, 1, 14, 14)   # bs*views, 1, 14, 14, views = 12
        pc, pc_mask = self.projector.forward(depths_var, T_c2ws.reshape(-1, 4, 4))
        pc = pc.reshape(bs, -1, 3)          # B, N, 3   N=14*14*12
        pc_mask = pc_mask.reshape(bs, -1)   # B, N
        pc_feat = rgbses.reshape(bs, -1, 768) # B, N, 768
        #pc_sem = sems.reshape(bs, -1, 40)   # B, N, 40
        #self.plt_pc(pc[0].cpu().numpy())

        # splat
        pc = pc - S_w2cs
        ones = torch.ones((*pc.shape[:2], 1), device=pc.device, dtype=pc.dtype)
        pc1 = torch.cat([pc, ones], dim=-1)                         # bs, N, 4
        pc1 = torch.matmul(pc1, T_w2cs.squeeze(1).transpose(1, 2))   # bs, N, 4
        pc = pc1[:, :, :3]  
        #self.plt_pc(pc[0].cpu().numpy())                                        # bs, N, 3

        viz = False
        bev_fts, bev_masks = self.projector.project_bev(pc, pc_mask, pc_feat)
        #my_bev_fts, my_bev_masks= self.projector.project_bev(pc, pc_mask, pc_feat)
        #bev_fts bs*11*11*768; bev_masks bs*11*11
        bev_masks = torch.ones_like(bev_masks)
        bev_fts = bev_fts.reshape(bs, -1, 768)
        bev_masks = bev_masks.reshape(bs, -1)
        bev_pos_fts = self.bev_pos_fts.expand(bs, -1, -1)
        bev_pos_fts = torch.cat([bev_gpos_ftses.expand(-1, BEV_DIM*BEV_DIM, -1), bev_pos_fts], dim=-1)
        batch.update({
            'bev_ftses': bev_fts,
            'bev_maskses': bev_masks,
            'bev_pos_ftses': bev_pos_fts,
        })

        return batch

    def prepare_path_and_current_bev(self, batch):
        if not self.reuse_last_bev:
            batch = self.lift_splat(batch)
            return self.lift_path_splat(batch)

        batch = self.lift_path_splat(batch)
        # The current viewpoint is the final viewpoint in each flattened path.
        # Its RGB/depth, camera transforms and global position feature are
        # identical to the final path entry for all R2R trajectory prefixes.
        last_indices = []
        total_steps = 0
        for path_len in batch['traj_step_lens']:
            total_steps += path_len
            last_indices.append(total_steps - 1)
        if total_steps != batch['bev_ftses'].size(0):
            raise ValueError('Trajectory lengths do not match projected BEV views')
        indices = torch.tensor(last_indices, device=batch['bev_ftses'].device)
        batch['bev_fts'] = batch['bev_ftses'].index_select(0, indices)
        batch['bev_masks'] = batch['bev_maskses'].index_select(0, indices)
        batch['bev_pos_fts'] = batch['bev_pos_ftses'].index_select(0, indices)
        return batch

    def lift_sem_splat(self, batch):
        rgbs = batch.pop('rgbs').float()
        depths = batch.pop('depths')#bs*views*1*14*14
        sems = batch.pop('sems')
        T_c2w = batch.pop('T_c2w')
        T_w2c = batch.pop('T_w2c')
        S_w2c = batch.pop('S_w2c')
        bev_gpos_fts = batch.pop('bev_gpos_fts')
        bs = rgbs.shape[0]

        # lift
        
        depths_var = (depths * 10).reshape(-1, 1, 14, 14)   # bs*views, 1, 14, 14
        pc, pc_mask = self.projector.forward(depths_var, T_c2w.reshape(-1, 4, 4))
        pc = pc.reshape(bs, -1, 3)          # B, N, 3
        pc_mask = pc_mask.reshape(bs, -1)   # B, N
        pc_feat = rgbs.reshape(bs, -1, 768) # B, N, 768
        pc_sem = sems.reshape(bs, -1, 40)   # B, N, 40

        # splat
        pc = pc - S_w2c
        ones = torch.ones((*pc.shape[:2], 1), device=pc.device, dtype=pc.dtype)
        pc1 = torch.cat([pc, ones], dim=-1)                         # bs, N, 4
        pc1 = torch.matmul(pc1, T_w2c.squeeze(1).transpose(1, 2))   # bs, N, 4
        pc = pc1[:, :, :3]                                          # bs, N, 3

        viz = False
        bev_fts, bev_masks, bev_sems, bev_sem_masks = self.projector.project_sem_bev(pc, pc_mask, pc_feat, pc_sem)
        if viz:
            feat_masks = []
            for bev_mask, bev_nav_mask in zip(bev_masks, batch['bev_nav_masks']):
                bev_mask = bev_mask.cpu().numpy()[:,:,None] * np.array([255,255,255])[None,None,:]
                bev_mask = bev_mask.astype(np.uint8)
                bev_nav_mask = bev_nav_mask.reshape(BEV_DIM, BEV_DIM).cpu().numpy()
                bev_mask[bev_nav_mask] = np.array([0,255,0]).astype(np.uint8)
                feat_masks.append(bev_mask)
            feat_masks = np.concatenate(feat_masks, axis=1)
            cv2.imwrite('tmp.png', feat_masks)

        bev_masks = torch.ones_like(bev_masks)
        bev_fts = bev_fts.reshape(bs, -1, 768)
        bev_masks = bev_masks.reshape(bs, -1)
        bev_pos_fts = self.bev_pos_fts.expand(bs, -1, -1)
        bev_pos_fts = torch.cat([bev_gpos_fts.expand(-1, BEV_DIM*BEV_DIM, -1), bev_pos_fts], dim=-1)
        bev_sems = bev_sems.reshape(bs, -1, 40)#bs,map_dim*mao_dim,40
        bev_sem_masks = bev_sem_masks.reshape(bs, -1)
        batch.update({
            'bev_fts': bev_fts,
            'bev_masks': bev_masks,
            'bev_pos_fts': bev_pos_fts,
            'bev_sems': bev_sems,
            'bev_sem_masks': bev_sem_masks
        })

        return batch



    def forward(self, batch, task, compute_loss=True):
        batch = defaultdict(lambda: None, batch)
        if task.startswith('mlm'):
            batch = self.prepare_path_and_current_bev(batch)
            batch = self.drop_feats(batch)
            return self.forward_mlm(
                batch['txt_ids'], batch['txt_lens'], batch['traj_view_img_fts'], batch['traj_view_dep_fts'],
                batch['traj_obj_img_fts'], batch['traj_loc_fts'], batch['traj_nav_types'], 
                batch['traj_step_lens'], batch['traj_vp_view_lens'], batch['traj_vp_obj_lens'], 
                batch['traj_vpids'], batch['traj_cand_vpids'], 
                batch['gmap_lens'], batch['gmap_step_ids'], batch['gmap_pos_fts'], 
                batch['gmap_pair_dists'], batch['gmap_vpids'], compute_loss,
                batch['bev_ftses'],batch['bev_maskses'],batch['bev_pos_ftses'],
                batch['bev_fts'],batch['bev_masks'],batch['bev_pos_fts'], batch['bev_cand_idxs'], batch['bev_nav_masks'],
                batch['bev_cand_idxses'], batch['bev_nav_maskses'], batch['txt_labels'], 
            )
        elif task.startswith('mrc'):
            return self.forward_mrc(
                batch['txt_ids'], batch['txt_lens'], batch['traj_view_img_fts'], 
                batch['traj_obj_img_fts'], batch['traj_loc_fts'], batch['traj_nav_types'], 
                batch['traj_step_lens'], batch['traj_vp_view_lens'], batch['traj_vp_obj_lens'], 
                batch['traj_vpids'], batch['traj_cand_vpids'], 
                batch['gmap_lens'], batch['gmap_step_ids'], batch['gmap_pos_fts'], 
                batch['gmap_pair_dists'], batch['gmap_vpids'], batch['vp_pos_fts'],
                batch['vp_view_mrc_masks'], batch['vp_view_probs'], 
                batch['vp_obj_mrc_masks'], batch['vp_obj_probs'], compute_loss
            )
        elif task.startswith('sap'):
            batch = self.prepare_path_and_current_bev(batch)
            batch = self.drop_feats(batch)
            return self.forward_sap(
                batch['txt_ids'], batch['txt_lens'], batch['traj_view_img_fts'], batch['traj_view_dep_fts'],
                batch['traj_obj_img_fts'], batch['traj_loc_fts'], batch['traj_nav_types'], 
                batch['traj_step_lens'], batch['traj_vp_view_lens'], batch['traj_vp_obj_lens'], 
                batch['traj_vpids'], batch['traj_cand_vpids'], 
                batch['gmap_lens'], batch['gmap_step_ids'], batch['gmap_pos_fts'], 
                batch['gmap_pair_dists'], batch['gmap_vpids'], batch['gmap_visited_masks'],
                batch['global_act_labels'], batch['local_act_labels'], compute_loss,
                batch['bev_ftses'],batch['bev_maskses'],batch['bev_pos_ftses'],
                batch['bev_fts'],batch['bev_masks'],batch['bev_pos_fts'], batch['bev_cand_idxs'], batch['bev_nav_masks'],
                batch['bev_cand_idxses'], batch['bev_nav_maskses'], batch['bev_path_idxs']
            )           
        elif task.startswith('map'):
            batch = self.prepare_path_and_current_bev(batch)
            batch = self.drop_feats(batch)
            return self.forward_map(
                batch['txt_ids'], batch['txt_lens'], batch['traj_view_img_fts'], batch['traj_view_dep_fts'],
                batch['traj_obj_img_fts'], batch['traj_loc_fts'], batch['traj_nav_types'], 
                batch['traj_step_lens'], batch['traj_vp_view_lens'], batch['traj_vp_obj_lens'], 
                batch['traj_vpids'], batch['traj_cand_vpids'], 
                batch['gmap_lens'], batch['gmap_step_ids'], batch['gmap_pos_fts'], 
                batch['gmap_pair_dists'], batch['gmap_vpids'], batch['gmap_visited_masks'],
                batch['bev_detail_map'], compute_loss,
                batch['bev_ftses'],batch['bev_maskses'],batch['bev_pos_ftses'],
                batch['bev_fts'],batch['bev_masks'],batch['bev_pos_fts'], batch['bev_cand_idxs'], batch['bev_nav_masks'],
                batch['bev_cand_idxses'], batch['bev_nav_maskses'], batch['bev_path_idxs']
            )        
        elif task.startswith('og'):
            return self.forward_og(
                batch['txt_ids'], batch['txt_lens'], batch['traj_view_img_fts'], 
                batch['traj_obj_img_fts'], batch['traj_loc_fts'], batch['traj_nav_types'], 
                batch['traj_step_lens'], batch['traj_vp_view_lens'], batch['traj_vp_obj_lens'], 
                batch['traj_vpids'], batch['traj_cand_vpids'], 
                batch['gmap_lens'], batch['gmap_step_ids'], batch['gmap_pos_fts'], 
                batch['gmap_pair_dists'], batch['gmap_vpids'], batch['vp_pos_fts'],
                batch['obj_labels'], compute_loss
            )
        elif task.startswith('valid_sap_og'):
            return self.forward_sap_og(
                batch['txt_ids'], batch['txt_lens'], batch['traj_view_img_fts'], 
                batch['traj_obj_img_fts'], batch['traj_loc_fts'], batch['traj_nav_types'], 
                batch['traj_step_lens'], batch['traj_vp_view_lens'], batch['traj_vp_obj_lens'], 
                batch['traj_vpids'], batch['traj_cand_vpids'], 
                batch['gmap_lens'], batch['gmap_step_ids'], batch['gmap_pos_fts'], 
                batch['gmap_pair_dists'], batch['gmap_vpids'], batch['vp_pos_fts'],
                batch['gmap_visited_masks'], batch['global_act_labels'], batch['local_act_labels'], 
                batch['obj_labels']
            )
        elif task.startswith('sem'):
            batch = self.lift_sem_splat(batch)
            batch = self.lift_path_splat(batch)
            batch = self.drop_feats(batch)
            return self.forward_sem(
                batch['txt_ids'], batch['txt_lens'], batch['traj_view_img_fts'], batch['traj_view_dep_fts'],
                batch['traj_obj_img_fts'], batch['traj_loc_fts'], batch['traj_nav_types'], 
                batch['traj_step_lens'], batch['traj_vp_view_lens'], batch['traj_vp_obj_lens'], 
                batch['traj_vpids'], batch['traj_cand_vpids'], 
                batch['gmap_lens'], batch['gmap_step_ids'], batch['gmap_pos_fts'], 
                batch['gmap_pair_dists'], batch['gmap_vpids'], batch['gmap_visited_masks'],
                batch['bev_sems'], batch['bev_sem_masks'], compute_loss,
                batch['bev_ftses'],batch['bev_maskses'],batch['bev_pos_ftses'],
                batch['bev_fts'],batch['bev_masks'],batch['bev_pos_fts'], batch['bev_cand_idxs'], batch['bev_nav_masks'],
                batch['bev_cand_idxses'], batch['bev_nav_maskses'], batch['bev_path_idxs']
            )
        elif task.startswith('masksem'):
            batch = self.lift_sem_splat(batch)
            batch = self.drop_feats(batch)
            return self.forward_masksem(
                batch['txt_ids'], batch['txt_lens'], 
                batch['traj_view_img_fts'], batch['traj_obj_img_fts'], batch['traj_view_dep_fts'], batch['traj_loc_fts'], batch['traj_nav_types'],  
                batch['traj_step_lens'], batch['traj_vp_view_lens'], batch['traj_vp_obj_lens'], batch['traj_vpids'], batch['traj_cand_vpids'], 
                batch['gmap_lens'], batch['gmap_step_ids'], batch['gmap_pos_fts'], batch['gmap_pair_dists'], batch['gmap_vpids'],
                batch['bev_fts'], batch['bev_pos_fts'], batch['bev_masks'], batch['bev_nav_masks'],
                batch['bev_sems'], batch['bev_sem_masks'], batch['bev_mrc_masks'], compute_loss
            )
        else:
            raise ValueError('invalid task')

    def forward_mlm(
        self, txt_ids, txt_lens, traj_view_img_fts, traj_view_dep_fts, traj_obj_img_fts, traj_loc_fts, traj_nav_types, 
        traj_step_lens, traj_vp_view_lens, traj_vp_obj_lens, traj_vpids, traj_cand_vpids,
        gmap_lens, gmap_step_ids, gmap_pos_fts, gmap_pair_dists, gmap_vpids, compute_loss,
        bev_ftses, bev_maskses, bev_pos_ftses, bev_fts, bev_masks, bev_pos_fts, bev_cand_idxs, bev_nav_masks, bev_cand_idxses, bev_nav_maskses, txt_labels
    ):
        txt_embeds = self.bert.forward_mlm(
            txt_ids, txt_lens, traj_view_img_fts, traj_view_dep_fts, traj_obj_img_fts, traj_loc_fts, traj_nav_types, 
            traj_step_lens, traj_vp_view_lens, traj_vp_obj_lens, traj_vpids, traj_cand_vpids,
            gmap_lens, gmap_step_ids, gmap_pos_fts, gmap_vpids,
            bev_ftses, bev_maskses, bev_pos_ftses, bev_cand_idxses, bev_nav_maskses,
            bev_fts, bev_masks, bev_pos_fts, bev_cand_idxs, bev_nav_masks,
        )

        # only compute masked tokens for better efficiency
        masked_output = self._compute_masked_hidden(txt_embeds, txt_labels != -1)
        prediction_scores = self.mlm_head(masked_output)

        if compute_loss:
            mask_loss = F.cross_entropy(
                prediction_scores, txt_labels[txt_labels != -1], reduction='none'
            )
            return mask_loss
        else:
            return prediction_scores

    def _compute_masked_hidden(self, hidden, mask):
        '''get only the masked region (don't compute unnecessary hiddens)'''
        mask = mask.unsqueeze(-1).expand_as(hidden)
        hidden_masked = hidden[mask].contiguous().view(-1, hidden.size(-1))
        return hidden_masked

    def forward_mrc(
        self, txt_ids, txt_lens, traj_view_img_fts, traj_obj_img_fts, traj_loc_fts, traj_nav_types, 
        traj_step_lens, traj_vp_view_lens, traj_vp_obj_lens, traj_vpids, traj_cand_vpids,
        gmap_lens, gmap_step_ids, gmap_pos_fts, gmap_pair_dists, gmap_vpids, vp_pos_fts,
        vp_view_mrc_masks, vp_view_probs, vp_obj_mrc_masks, vp_obj_probs, compute_loss=True
    ):
        _, vp_embeds = self.bert(
            txt_ids, txt_lens, traj_view_img_fts, traj_obj_img_fts, traj_loc_fts, traj_nav_types, 
            traj_step_lens, traj_vp_view_lens, traj_vp_obj_lens, traj_vpids, traj_cand_vpids,
            gmap_lens, gmap_step_ids, gmap_pos_fts, gmap_pair_dists, gmap_vpids, vp_pos_fts,
            return_gmap_embeds=False
        )#bs,121,768
        
        vp_view_lens = [x[-1] for x in torch.split(traj_vp_view_lens, traj_step_lens)]
        vp_view_embeds = pad_tensors_wgrad(
            [x[1:view_len+1] for x, view_len in zip(vp_embeds, vp_view_lens)]
        )   # [stop] at 0
        # vp_view_mrc_masks = vp_view_mrc_masks[:, :vp_view_embeds.size(1)]
        
        # only compute masked regions for better efficient=cy
        view_masked_output = self._compute_masked_hidden(vp_view_embeds, vp_view_mrc_masks)
        view_prediction_soft_labels = self.image_classifier(view_masked_output)
        view_mrc_targets = self._compute_masked_hidden(vp_view_probs, vp_view_mrc_masks)

        if traj_obj_img_fts is not None:
            vp_obj_lens = [x[-1] for x in torch.split(traj_vp_obj_lens, traj_step_lens)]
            vp_obj_embeds = pad_tensors_wgrad(
                [x[view_len+1:view_len+obj_len+1] for x, view_len, obj_len in zip(vp_embeds, vp_view_lens, vp_obj_lens)]
            )
            # vp_obj_mrc_masks = vp_obj_mrc_masks[:, :vp_obj_embeds.size(1)]
            obj_masked_output = self._compute_masked_hidden(vp_obj_embeds, vp_obj_mrc_masks)
            if self.obj_classifier is None:
                obj_prediction_soft_labels = self.image_classifier(obj_masked_output)
            else:
                obj_prediction_soft_labels = self.obj_classifier(obj_masked_output)
            obj_mrc_targets = self._compute_masked_hidden(vp_obj_probs, vp_obj_mrc_masks)
        else:
            obj_prediction_soft_labels, obj_mrc_targets = None, None

        if compute_loss:
            view_prediction_soft_labels = F.log_softmax(view_prediction_soft_labels, dim=-1)
            view_mrc_loss = F.kl_div(view_prediction_soft_labels, view_mrc_targets, reduction='none').sum(dim=1)
            if obj_prediction_soft_labels is None:
                mrc_loss = view_mrc_loss
            else:
                obj_prediction_soft_labels = F.log_softmax(obj_prediction_soft_labels, dim=-1)
                obj_mrc_loss = F.kl_div(obj_prediction_soft_labels, obj_mrc_targets, reduction='none').sum(dim=1)
                mrc_loss = torch.cat([view_mrc_loss, obj_mrc_loss], 0)
            return mrc_loss
        else:
            return view_prediction_soft_labels, view_mrc_targets, obj_prediction_soft_labels, obj_mrc_targets

    def index_cand_embeds(self, nav_masks, embeds, cand_idxs):
        bs, max_len = cand_idxs.size(0), cand_idxs.size(1)
        batch_idxs = torch.arange(bs)[:,None].repeat(1, max_len).to(cand_idxs.device)
        cand_embeds = embeds[batch_idxs, cand_idxs]
        cand_masks = nav_masks[batch_idxs, cand_idxs]
        return cand_embeds, cand_masks
 
    def forward_sap(
        self, txt_ids, txt_lens, traj_view_img_fts, traj_view_dep_fts, traj_obj_img_fts, traj_loc_fts, traj_nav_types, 
        traj_step_lens, traj_vp_view_lens, traj_vp_obj_lens, traj_vpids, traj_cand_vpids,
        gmap_lens, gmap_step_ids, gmap_pos_fts, gmap_pair_dists, gmap_vpids, gmap_visited_masks, 
        global_act_labels, local_act_labels, compute_loss,
        bev_ftses, bev_maskses, bev_pos_ftses, 
        bev_fts, bev_masks, bev_pos_fts, bev_cand_idxs, bev_nav_masks,
        bev_cand_idxses, bev_nav_maskses, bev_path_idxs, 
        ):
        
        batch_size = txt_ids.size(0)
        gmap_embeds, bev_embeds = self.bert(
            txt_ids, txt_lens, traj_view_img_fts, traj_view_dep_fts, traj_obj_img_fts, traj_loc_fts, traj_nav_types, 
        traj_step_lens, traj_vp_view_lens, traj_vp_obj_lens, traj_vpids, traj_cand_vpids,
        gmap_lens, gmap_step_ids, gmap_pos_fts, gmap_pair_dists, gmap_vpids,
        bev_ftses, bev_maskses, bev_pos_ftses, bev_cand_idxses, bev_nav_maskses,
        bev_fts, bev_masks, bev_pos_fts, bev_cand_idxs, bev_nav_masks,
        bev_path_idxs, return_gmap_embeds=True
        )
        
        if self.sap_fuse_linear is None:
            fuse_weights = 0.5
        else:
            CENTER = (self.config.bev_dim*self.config.bev_dim-1) // 2
            fuse_weights = torch.sigmoid(self.sap_fuse_linear(
                torch.cat([gmap_embeds[:, 0], bev_embeds[:, CENTER]], 1)
            ))

        global_logits = self.global_sap_head(gmap_embeds).squeeze(2) * fuse_weights
        global_logits.masked_fill_(gmap_visited_masks, -float('inf'))
        global_logits.masked_fill_(gen_seq_masks(gmap_lens).logical_not(), -float('inf'))

        cand_embeds, cand_masks = self.index_cand_embeds(bev_nav_masks, bev_embeds, bev_cand_idxs)
        local_logits = self.local_sap_head(cand_embeds).squeeze(2) * (1 - fuse_weights)
        local_logits.masked_fill_(cand_masks.logical_not(), -float('inf'))

        # fusion
        fused_logits = torch.clone(global_logits)
        fused_logits[:, 0] += local_logits[:, 0]   # stop
        for i in range(batch_size):
            visited_nodes = set([vp for vp, mask in zip(gmap_vpids[i], gmap_visited_masks[i]) if mask])
            tmp = {}
            bw_logits = 0
            for j, cand_vpid in enumerate([None] + traj_cand_vpids[i][-1]):
                if j > 0:
                    if cand_vpid in visited_nodes:
                        bw_logits += local_logits[i, j]
                    else:
                        tmp[cand_vpid] = local_logits[i, j]
            for j, vp in enumerate(gmap_vpids[i]):
                if j > 0 and vp not in visited_nodes:
                    if vp in tmp:
                        fused_logits[i, j] += tmp[vp]
                    else:
                        fused_logits[i, j] += bw_logits

        if compute_loss:
            global_losses = F.cross_entropy(global_logits, global_act_labels, reduction='none')
            local_losses = F.cross_entropy(local_logits, local_act_labels, reduction='none')
            fused_losses = F.cross_entropy(fused_logits, global_act_labels, reduction='none')
            losses = global_losses + local_losses + fused_losses
            return losses
        else:
            return global_logits, local_logits, fused_logits, global_act_labels, local_act_labels

    def forward_og(
        self, txt_ids, txt_lens, traj_view_img_fts, traj_obj_img_fts, traj_loc_fts, traj_nav_types, 
        traj_step_lens, traj_vp_view_lens, traj_vp_obj_lens, traj_vpids, traj_cand_vpids,
        gmap_lens, gmap_step_ids, gmap_pos_fts, gmap_pair_dists, gmap_vpids, vp_pos_fts,
        obj_labels, compute_loss
    ):
        gmap_embeds, vp_embeds = self.bert.forward(
            txt_ids, txt_lens, traj_view_img_fts, traj_obj_img_fts, traj_loc_fts, traj_nav_types, 
            traj_step_lens, traj_vp_view_lens, traj_vp_obj_lens, traj_vpids, traj_cand_vpids,
            gmap_lens, gmap_step_ids, gmap_pos_fts, gmap_pair_dists, gmap_vpids, vp_pos_fts,
            return_gmap_embeds=False
        )

        vp_view_lens = [x[-1] for x in torch.split(traj_vp_view_lens, traj_step_lens, 0)]
        vp_obj_lens = [x[-1] for x in torch.split(traj_vp_obj_lens, traj_step_lens, 0)]
        obj_embeds = pad_tensors_wgrad([
            x[1+view_len: 1+view_len+obj_len] for x, view_len, obj_len in zip(vp_embeds, vp_view_lens, vp_obj_lens)
        ])
        obj_masks = gen_seq_masks(torch.stack(vp_obj_lens, 0))

        obj_logits = self.og_head(obj_embeds).squeeze(2)
        obj_logits.masked_fill_(obj_masks.logical_not(), -float('inf'))

        if compute_loss:
            losses = F.cross_entropy(obj_logits, obj_labels, reduction='none')
            return losses
        else:
            return obj_logits

    def forward_sap_og(
        self, txt_ids, txt_lens, traj_view_img_fts, traj_obj_img_fts, traj_loc_fts, traj_nav_types, 
        traj_step_lens, traj_vp_view_lens, traj_vp_obj_lens, traj_vpids, traj_cand_vpids,
        gmap_lens, gmap_step_ids, gmap_pos_fts, gmap_pair_dists, gmap_vpids, vp_pos_fts,
        gmap_visited_masks, global_act_labels, local_act_labels, obj_labels
    ):
        batch_size = txt_ids.size(0)

        gmap_embeds, vp_embeds = self.bert(
            txt_ids, txt_lens, traj_view_img_fts, traj_obj_img_fts, traj_loc_fts, traj_nav_types, 
            traj_step_lens, traj_vp_view_lens, traj_vp_obj_lens, traj_vpids, traj_cand_vpids,
            gmap_lens, gmap_step_ids, gmap_pos_fts, gmap_pair_dists, gmap_vpids, vp_pos_fts,
        )
        
        if self.sap_fuse_linear is None:
            fuse_weights = 0.5
        else:
            fuse_weights = torch.sigmoid(self.sap_fuse_linear(
                torch.cat([gmap_embeds[:, 0], vp_embeds[:, 0]], 1)
            ))

        global_logits = self.global_sap_head(gmap_embeds).squeeze(2) * fuse_weights
        global_logits.masked_fill_(gmap_visited_masks, -float('inf'))
        global_logits.masked_fill_(gen_seq_masks(gmap_lens).logical_not(), -float('inf'))

        local_logits = self.local_sap_head(vp_embeds).squeeze(2) * (1 - fuse_weights)
        vp_nav_masks = pad_tensors_wgrad(
            [x[-1]!=1 for x in torch.split(traj_nav_types, traj_step_lens)]
        )[:, :local_logits.size(1)-1]
        vp_nav_masks = torch.cat(
            [torch.zeros(len(vp_nav_masks), 1).bool().to(vp_nav_masks.device), vp_nav_masks], 1
        )   # add [stop]
        local_logits.masked_fill_(vp_nav_masks, -float('inf'))

        # fusion
        fused_logits = torch.clone(global_logits)
        fused_logits[:, 0] += local_logits[:, 0]   # stop
        for i in range(batch_size):
            visited_nodes = set([vp for vp, mask in zip(gmap_vpids[i], gmap_visited_masks[i]) if mask])
            tmp = {}
            bw_logits = 0
            for j, cand_vpid in enumerate(traj_cand_vpids[i][-1]):
                if cand_vpid in visited_nodes:
                    bw_logits += local_logits[i, j+1]
                else:
                    tmp[cand_vpid] = local_logits[i, j+1]
            for j, vp in enumerate(gmap_vpids[i]):
                if j > 0 and vp not in visited_nodes:
                    if vp in tmp:
                        fused_logits[i, j] += tmp[vp]
                    else:
                        fused_logits[i, j] += bw_logits

        vp_view_lens = [x[-1] for x in torch.split(traj_vp_view_lens, traj_step_lens, 0)]
        vp_obj_lens = [x[-1] for x in torch.split(traj_vp_obj_lens, traj_step_lens, 0)]
        obj_embeds = pad_tensors_wgrad([
            x[1+view_len: 1+view_len+obj_len] for x, view_len, obj_len in zip(vp_embeds, vp_view_lens, vp_obj_lens)
        ])
        obj_masks = gen_seq_masks(torch.stack(vp_obj_lens, 0))

        obj_logits = self.og_head(obj_embeds).squeeze(2)
        obj_logits.masked_fill_(obj_masks.logical_not(), -float('inf'))
        
        return global_logits, local_logits, fused_logits, obj_logits
 
    def forward_map(
        self, txt_ids, txt_lens, traj_view_img_fts, traj_view_dep_fts, traj_obj_img_fts, traj_loc_fts, traj_nav_types, 
        traj_step_lens, traj_vp_view_lens, traj_vp_obj_lens, traj_vpids, traj_cand_vpids,
        gmap_lens, gmap_step_ids, gmap_pos_fts, gmap_pair_dists, gmap_vpids, gmap_visited_masks, 
        bev_detail_map, compute_loss,
        bev_ftses, bev_maskses, bev_pos_ftses, 
        bev_fts, bev_masks, bev_pos_fts, bev_cand_idxs, bev_nav_masks,
        bev_cand_idxses, bev_nav_maskses, bev_path_idxs, 
        ):
        criterion_mse = torch.nn.MSELoss(reduction='none')
        _, bev_embeds = self.bert(
            txt_ids, txt_lens, traj_view_img_fts, traj_view_dep_fts, traj_obj_img_fts, traj_loc_fts, traj_nav_types, 
        traj_step_lens, traj_vp_view_lens, traj_vp_obj_lens, traj_vpids, traj_cand_vpids,
        gmap_lens, gmap_step_ids, gmap_pos_fts, gmap_pair_dists, gmap_vpids,
        bev_ftses, bev_maskses, bev_pos_ftses, bev_cand_idxses, bev_nav_maskses,
        bev_fts, bev_masks, bev_pos_fts, bev_cand_idxs, bev_nav_masks,
        bev_path_idxs, return_gmap_embeds=True
        )
        
        map_logits = self.local_map_head(bev_embeds).squeeze(2) #bs, 121, 25
        map_logits = map_logits.to(torch.float32)
        bev_detail_map = bev_detail_map.squeeze(1).to(torch.float32)

        if compute_loss:
            
            local_losses = criterion_mse(map_logits, bev_detail_map).reshape(-1, map_logits.shape[-1])
            #total_loss = torch.sum(local_losses, dim=-1) / map_logits.shape[1]
            return 10.*local_losses
        else:
            return map_logits, bev_detail_map#bs,121,25


    def forward_sem(
        self, txt_ids, txt_lens, traj_view_img_fts, traj_view_dep_fts, traj_obj_img_fts, traj_loc_fts, traj_nav_types, 
        traj_step_lens, traj_vp_view_lens, traj_vp_obj_lens, traj_vpids, traj_cand_vpids,
        gmap_lens, gmap_step_ids, gmap_pos_fts, gmap_pair_dists, gmap_vpids, gmap_visited_masks, bev_sems, bev_sem_masks, compute_loss,
        bev_ftses, bev_maskses, bev_pos_ftses, 
        bev_fts, bev_masks, bev_pos_fts, bev_cand_idxs, bev_nav_masks,
        bev_cand_idxses, bev_nav_maskses, bev_path_idxs
        
    ):

        _, bev_embeds = self.bert(
            txt_ids, txt_lens, traj_view_img_fts, traj_view_dep_fts, traj_obj_img_fts, traj_loc_fts, traj_nav_types, 
        traj_step_lens, traj_vp_view_lens, traj_vp_obj_lens, traj_vpids, traj_cand_vpids,
        gmap_lens, gmap_step_ids, gmap_pos_fts, gmap_pair_dists, gmap_vpids,
        bev_ftses, bev_maskses, bev_pos_ftses, bev_cand_idxses, bev_nav_maskses,
        bev_fts, bev_masks, bev_pos_fts, bev_cand_idxs, bev_nav_masks,
        bev_path_idxs, return_gmap_embeds=True
        )

        masked_output = self._compute_masked_hidden(bev_embeds, bev_sem_masks)
        sem_logits = self.local_sem_head(masked_output)
        sem_labels = bev_sems[bev_sem_masks].float()

        if compute_loss:
            sem_loss = F.binary_cross_entropy_with_logits(sem_logits, sem_labels, reduction='none')
            return 10.*sem_loss
        else:
            return sem_logits, sem_labels

    def forward_masksem(
        self, txt_ids, txt_lens, traj_view_img_fts, traj_view_dep_fts, traj_obj_img_fts, traj_loc_fts, traj_nav_types, 
        traj_step_lens, traj_vp_view_lens, traj_vp_obj_lens, traj_vpids, traj_cand_vpids,
        gmap_lens, gmap_step_ids, gmap_pos_fts, gmap_pair_dists, gmap_vpids,
        bev_fts, bev_pos_fts, bev_masks, bev_nav_masks,
        bev_sems, bev_sem_masks, bev_mrc_masks, compute_loss
    ):
        
        
        bev_mrc_masks_ext = bev_mrc_masks.unsqueeze(-1).expand_as(bev_fts)
        bev_fts = bev_fts.data.masked_fill(bev_mrc_masks_ext, 0)

        bev_embeds = self.bert.forward_sem(
            txt_ids, txt_lens, traj_view_img_fts, traj_view_dep_fts, traj_obj_img_fts, traj_loc_fts, traj_nav_types, 
            traj_step_lens, traj_vp_view_lens, traj_vp_obj_lens, traj_vpids, traj_cand_vpids,
            gmap_lens, gmap_step_ids, gmap_pos_fts, gmap_pair_dists, gmap_vpids,
            bev_fts, bev_pos_fts, bev_masks, bev_nav_masks, sem_pred_token=self.sem_pred_token
        )
        
        masked_output = self._compute_masked_hidden(bev_embeds, bev_sem_masks & bev_mrc_masks)
        sem_logits = self.local_sem_head(masked_output)
        sem_labels = bev_sems[bev_sem_masks & bev_mrc_masks].float()

        if compute_loss:
            sem_loss = F.binary_cross_entropy_with_logits(sem_logits, sem_labels, reduction='none')
            return sem_loss
        else:
            return sem_logits, sem_labels
