import os
import sys
import json
import argparse
import math
import time
from collections import defaultdict
from easydict import EasyDict
from tqdm import tqdm

import torch
import torch.nn.functional as F
import torch.distributed as dist

from torch.cuda.amp import autocast, GradScaler

from transformers import AutoTokenizer, PretrainedConfig
from transformers import AutoModel

from utils.logger import LOGGER, TB_LOGGER, RunningMeter, add_log_to_file
from utils.save import ModelSaver, save_training_meta
from utils.misc import NoOp, set_dropout, set_random_seed, set_cuda, wrap_model
from utils.distributed import all_gather

from optim import get_lr_sched
from optim.misc import build_optimizer

from parser import load_parser, parse_with_config

from data.loader import MetaLoader, PrefetchLoader, build_dataloader
from data.dataset import R2RTextPathData
from data.tasks import (
    MlmDataset, mlm_collate,
    MrcDataset, mrc_collate,
    SapDataset, sap_collate,
    MapDataset, map_collate)

from model.pretrain_cmt import GlocalTextPathCMTPreTraining
# The semantic-grid auxiliary task is not part of the paper's three-task R2R
# pretraining recipe.  Its optional metrics module is absent from this release.
try:
    from utils.mlabel_utils import ID2LABEL, AUC, MultiLabelReport
except ImportError:
    ID2LABEL = AUC = MultiLabelReport = None

def create_dataloaders(
    data_cfg, nav_db, tok, is_train: bool, device: torch.device, opts
):
    dataloaders = {}
    for k, task_name in enumerate(data_cfg.tasks):
        if task_name == 'mlm':
            task_dataset = MlmDataset(nav_db, tok, end_vp_pos_ratio=0.75)
            task_collate_fn = mlm_collate
        elif task_name == 'sap':
            task_dataset = SapDataset(nav_db, tok, end_vp_pos_ratio=0.2)
            task_collate_fn = sap_collate
        elif task_name == 'map':
            task_dataset = MapDataset(nav_db, tok, end_vp_pos_ratio=0.2)
            task_collate_fn = map_collate
        else:
            raise ValueError(f'Undefined task {task}')

        LOGGER.info(f"{task_name}: {len(task_dataset)} samples loaded")

        task_loader, pre_epoch = build_dataloader(
            task_name, task_dataset, task_collate_fn, is_train, opts
        )

        if is_train:
            ratio = data_cfg.mix_ratio[k]
            dataloaders[task_name] = (task_loader, ratio, pre_epoch)
        else:
            dataloaders[task_name] = PrefetchLoader(task_loader, device)
    return dataloaders


def main(opts):
    default_gpu, n_gpu, device = set_cuda(opts)
    gah_only = os.environ.get('STBOOSTER_GAH_ONLY') == '1'
    gah_resume = os.environ.get('STBOOSTER_GAH_RESUME') == '1'

    if default_gpu:
        LOGGER.info(
            'device: {} n_gpu: {}, distributed training: {}, 16-bits training: {}'.format(
                device, n_gpu, bool(opts.local_rank != -1), opts.fp16
            )
        )
 
    seed = opts.seed
    if opts.local_rank != -1:
        seed += opts.rank
    set_random_seed(seed)

    if default_gpu:
        save_training_meta(opts)
        TB_LOGGER.create(os.path.join(opts.output_dir, 'logs'))
        pbar = tqdm(total=opts.num_train_steps)
        model_saver = ModelSaver(os.path.join(opts.output_dir, 'ckpts'))
        add_log_to_file(os.path.join(opts.output_dir, 'logs', 'log.txt'))
    else:
        LOGGER.disabled = True
        pbar = NoOp()
        model_saver = NoOp()

    # Model config
    model_config = PretrainedConfig.from_json_file(opts.model_config)
    model_config.pretrain_tasks = []
    for train_dataset_config in opts.train_datasets.values():
        model_config.pretrain_tasks.extend(train_dataset_config['tasks'])
    model_config.pretrain_tasks = set(model_config.pretrain_tasks)
    if gah_only:
        # Keep the complete pretrained architecture in the saved GAH model.
        # The online value model requires the shared SAP and fusion tensors,
        # even though this stage optimizes only the MAP/GAHP objective.
        model_config.pretrain_tasks.update(('mlm', 'sap', 'map'))

    tokenizer = AutoTokenizer.from_pretrained("../bert_config/bert-base-uncased")

    # Prepare model
    resume_state = None
    if opts.checkpoint:
        checkpoint = torch.load(opts.checkpoint, map_location='cpu')
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            if not gah_only or gah_resume:
                resume_state = checkpoint
            checkpoint = checkpoint['state_dict']
    else:
        checkpoint = {}
        if opts.init_pretrained == 'bert':
            tmp = AutoModel.from_pretrained(model_config.lang_bert_name)
            for param_name, param in tmp.named_parameters():
                checkpoint[param_name] = param
            if model_config.lang_bert_name == 'xlm-roberta-base':
                # embeddings.token_type_embeddings.weight (1 -> 2, the second is for image embedding)
                checkpoint['embeddings.token_type_embeddings.weight'] = torch.cat(
                    [checkpoint['embeddings.token_type_embeddings.weight']] * 2, 0
                )
            del tmp
        elif opts.init_pretrained == 'lxmert':
            tmp = torch.load(
                '../data/pretrain/datasets/pretrained/LXMERT/model_LXRT.pth',
                map_location=lambda storage, loc: storage
            )
            for param_name, param in tmp.items():
                param_name = param_name.replace('module.', '')
                if 'bert.encoder.layer' in param_name:
                    param_name = param_name.replace('bert.encoder.layer', 'bert.lang_encoder.layer')
                    checkpoint[param_name] = param
                elif 'bert.encoder.x_layers' in param_name:
                    param_name1 = param_name.replace('bert.encoder.x_layers', 'bert.local_encoder.encoder.x_layers')
                    param_name2 = param_name.replace('bert.encoder.x_layers', 'bert.global_encoder.encoder.x_layers')
                    checkpoint[param_name1] = checkpoint[param_name2] = param
                elif 'cls.predictions' in param_name:
                    param_name = param_name.replace('cls.predictions', 'mlm_head.predictions')
                    checkpoint[param_name] = param
                else:
                    checkpoint[param_name] = param
            del tmp
    
    model_class = GlocalTextPathCMTPreTraining
    
    # update some training configs
    model = model_class.from_pretrained(
        pretrained_model_name_or_path=None, config=model_config, state_dict=checkpoint
    )
    if gah_only:
        train_mode = os.environ.get('STBOOSTER_GAH_TRAIN_MODE', 'head')
        for name, parameter in model.named_parameters():
            trainable = name.startswith('local_map_head.') or (
                train_mode == 'encoder' and name.startswith('bert.')
            )
            parameter.requires_grad_(trainable)
    model.train()
    set_dropout(model, opts.dropout)
    model = wrap_model(model, device, opts.local_rank)
    del checkpoint
    
    # load data training set
    data_cfg = EasyDict(opts.train_datasets['R2R'])
    train_nav_db = R2RTextPathData(
        data_cfg.train_traj_files, 
        data_cfg.img_ft_file, data_cfg.dep_ft_file,
        data_cfg.img_grid_file, data_cfg.dep_grid_file,
        data_cfg.scanvp_cands_file, data_cfg.connectivity_dir,
        data_cfg.get('sem_file'),
        image_prob_size=model_config.image_prob_size,
        image_feat_size=model_config.image_feat_size, 
        depth_feat_size=model_config.depth_feat_size,
        angle_feat_size=model_config.angle_feat_size,
        max_txt_len=opts.max_txt_len, in_memory=True,
        val_sample_num=None
    )
    val_nav_db = R2RTextPathData(
        data_cfg.val_seen_traj_files,
        data_cfg.img_ft_file, data_cfg.dep_ft_file,
        data_cfg.img_grid_file, data_cfg.dep_grid_file,
        data_cfg.scanvp_cands_file, data_cfg.connectivity_dir,
        data_cfg.get('sem_file'),
        image_prob_size=model_config.image_prob_size,
        image_feat_size=model_config.image_feat_size, 
        depth_feat_size=model_config.depth_feat_size, 
        angle_feat_size=model_config.angle_feat_size,
        max_txt_len=opts.max_txt_len, in_memory=True,
        val_sample_num=opts.val_sample_num
    )
    val2_nav_db = R2RTextPathData(
        data_cfg.val_unseen_traj_files,
        data_cfg.img_ft_file, data_cfg.dep_ft_file,
        data_cfg.img_grid_file, data_cfg.dep_grid_file,
        data_cfg.scanvp_cands_file, data_cfg.connectivity_dir,
        data_cfg.get('sem_file'),
        image_prob_size=model_config.image_prob_size,
        image_feat_size=model_config.image_feat_size, 
        depth_feat_size=model_config.depth_feat_size, 
        angle_feat_size=model_config.angle_feat_size,
        max_txt_len=opts.max_txt_len, in_memory=True,
        val_sample_num=opts.val_sample_num
    )

    # Build data loaders
    train_dataloaders = create_dataloaders(
        data_cfg, train_nav_db, tokenizer, True, device, opts
    )
    val_dataloaders = create_dataloaders(
        data_cfg, val_nav_db, tokenizer, False, device, opts
    )
    val2_dataloaders = create_dataloaders(
        data_cfg, val2_nav_db, tokenizer, False, device, opts
    )
    meta_loader = MetaLoader(
        train_dataloaders,
        accum_steps=opts.gradient_accumulation_steps,
        distributed=opts.local_rank != -1,
        device=device
    )
    meta_loader = PrefetchLoader(meta_loader, device)

    # Prepare optimizer
    global_step = 0
    optimizer = build_optimizer(model, opts)
    task2scaler = {t: i for i, t in enumerate(train_dataloaders.keys())}
    if opts.checkpoint and (not gah_only or gah_resume):
        if resume_state is not None:
            optim_ckpt = resume_state
        else:
            optim_ckpt = torch.load(
                opts.checkpoint.replace('model_step', 'train_state'), map_location='cpu'
            )
        global_step = optim_ckpt['step']
        TB_LOGGER._global_step = global_step
        optimizer.load_state_dict(optim_ckpt['optimizer'])
        if default_gpu:
            pbar.update(global_step)

    if opts.fp16:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        grad_scaler = GradScaler(enabled=(amp_dtype == torch.float16))
        LOGGER.info('Mixed precision dtype: %s', amp_dtype)

    LOGGER.info(f"***** Running training with {opts.world_size} GPUs *****")
    LOGGER.info("  Batch size = %d", opts.train_batch_size if opts.local_rank == -1 else opts.train_batch_size * opts.world_size)
    LOGGER.info("  Accumulate steps = %d", opts.gradient_accumulation_steps)
    LOGGER.info("  Num steps = %d", opts.num_train_steps)

    # to compute training statistics
    task2loss = {task: RunningMeter(f'loss/{task}')
                 for task in train_dataloaders.keys()}

    n_examples = defaultdict(int)
    n_in_units = defaultdict(int)
    n_loss_units = defaultdict(int)
    grad_norm = 0

    start_time = time.time()
    # quick hack for amp delay_unscale bug
    optimizer.zero_grad()
    optimizer.step()
    for step, (name, batch) in enumerate(meta_loader):
        # forward pass
        n_examples[name] += batch['txt_ids'].size(0)
        # Keep token counts on the GPU until the periodic throughput log.
        n_in_units[name] += batch['txt_lens'].sum()
        task = name.split('_')[0]
        # print(name, task)
        # for k, v in batch.items():
        #     print(k, v.size())
        # continue
        if opts.fp16:
            with autocast(dtype=amp_dtype):
                loss = model(batch, task=task, compute_loss=True)
        else:
            loss = model(batch, task=task, compute_loss=True)

        n_loss_units[name] += loss.size(0)
        loss = loss.mean()  # loss is not normalized in model
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise RuntimeError(f'Non-finite {task} loss at optimizer step {global_step + 1}: {loss_value}')
        if os.environ.get('STBOOSTER_SMOKE') == '1':
            LOGGER.info('SMOKE train task=%s step=%d loss=%.6f', task, global_step + 1, loss_value)

        # backward pass
        if args.gradient_accumulation_steps > 1: # average loss 
            loss = loss / args.gradient_accumulation_steps

        delay_unscale = (step+1) % opts.gradient_accumulation_steps != 0
        if opts.fp16:
            grad_scaler.scale(loss).backward()
        else:
            loss.backward()

        task2loss[name](
            loss.item() if args.gradient_accumulation_steps > 1 else loss_value
        )

        # optimizer update and logging
        if (step + 1) % opts.gradient_accumulation_steps == 0:
            global_step += 1

            # learning rate scheduling
            lr_this_step = get_lr_sched(global_step, opts)
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_this_step * param_group.get('lr_scale', 1.0)
            TB_LOGGER.add_scalar('lr', lr_this_step, global_step)

            # log loss
            # NOTE: not gathered across GPUs for efficiency
            TB_LOGGER.log_scalar_dict({ll.name: ll.val
                                       for ll in task2loss.values()
                                       if ll.val is not None})
            TB_LOGGER.step()

            # update model params
            if opts.grad_norm != -1:
                if opts.fp16:
                    grad_scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), opts.grad_norm
                )
                grad_norm_value = grad_norm.item()
                if not math.isfinite(grad_norm_value):
                    raise RuntimeError(f'Non-finite gradient norm for {task} at step {global_step}')
                # print(step, name, grad_norm)
                # for k, v in model.named_parameters():
                #     if v.grad is not None:
                #         v = torch.norm(v).data.item()
                #         print(k, v)
                TB_LOGGER.add_scalar('grad_norm', grad_norm_value, global_step)
            if opts.fp16:
                grad_scaler.step(optimizer)
                grad_scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad()
            pbar.update(1)

            if global_step % opts.log_steps == 0:
                # monitor training throughput
                LOGGER.info(f'==============Step {global_step}===============')
                for t in train_dataloaders.keys():
                    tot_ex = n_examples[t]
                    ex_per_sec = int(tot_ex / (time.time() - start_time))
                    tot_in = n_in_units[t]
                    in_per_sec = int(tot_in / (time.time() - start_time))
                    tot_l = n_loss_units[t]
                    l_per_sec = int(tot_l / (time.time() - start_time))
                    LOGGER.info(f'{t}: {tot_ex} examples trained at '
                                f'{ex_per_sec} ex/s')
                    TB_LOGGER.add_scalar(f'perf/{t}_ex_per_s', ex_per_sec,
                                         global_step)
                    TB_LOGGER.add_scalar(f'perf/{t}_in_per_s', in_per_sec,
                                         global_step)
                    TB_LOGGER.add_scalar(f'perf/{t}_loss_per_s', l_per_sec,
                                         global_step)
                LOGGER.info('===============================================')

            if global_step % opts.valid_steps == 0:
                LOGGER.info(f'------Step {global_step}: start validation seen------')
                validate(model, val_dataloaders, setname='_seen')
                LOGGER.info(f'------Step {global_step}: start validation unseen------')
                validate(model, val2_dataloaders, setname='_unseen')
                model_saver.save(model, global_step, optimizer)
        if global_step >= opts.num_train_steps:
            break
    if global_step % opts.valid_steps != 0:
        LOGGER.info(f'------Step {global_step}: start validation seen------')
        validate(model, val_dataloaders, setname='_seen')
        LOGGER.info(f'------Step {global_step}: start validation unseen------')
        validate(model, val2_dataloaders, setname='_unseen')
        model_saver.save(model, global_step, optimizer)  


def validate(model, val_dataloaders, setname=''):
    model.eval()
    for task, loader in val_dataloaders.items():
        LOGGER.info(f"validate val{setname} on {task} task")
        if task.startswith('mlm'):
            val_log = validate_mlm(model, loader)
        elif task.startswith('sap'):
            val_log = validate_sap(model, loader)
        elif task.startswith('map'):
            val_log = validate_map(model, loader)
        elif task.startswith('sem'):
            val_log = validate_sem(model, loader)
        else:
            raise ValueError(f'Undefined task {task}')
        val_log = {f'val{setname}_{task}_{k}': v for k, v in val_log.items()}
        TB_LOGGER.log_scalar_dict(
            {f'valid{setname}_{task}/{k}': v for k, v in val_log.items()}
        )
    model.train()


@torch.no_grad()
def validate_mlm(model, val_loader):
    LOGGER.info("start running MLM validation...")
    val_loss = 0
    n_correct = 0
    n_word = 0
    batch_metrics = []
    st = time.time()
    for i, batch in enumerate(val_loader):
        scores = model(batch, task='mlm', compute_loss=False)
        labels = batch['txt_labels']
        labels = labels[labels != -1]
        loss = F.cross_entropy(scores, labels, reduction='sum')
        correct = (scores.max(dim=-1)[1] == labels).sum()
        # float32 losses and integer counts convert exactly to float64.  Keep
        # the per-batch scalars on the GPU, then reproduce the original Python
        # accumulation order after one device-to-host transfer.
        batch_metrics.append(torch.stack((loss.double(), correct.double())))
        n_word += labels.numel()
    if batch_metrics:
        for batch_loss, batch_correct in torch.stack(batch_metrics).cpu().tolist():
            val_loss += batch_loss
            n_correct += int(batch_correct)
    gathered = all_gather((val_loss, n_correct, n_word))
    val_loss = sum(values[0] for values in gathered)
    n_correct = sum(values[1] for values in gathered)
    n_word = sum(values[2] for values in gathered)
    tot_time = time.time()-st
    val_loss /= n_word
    acc = n_correct / n_word
    val_log = {'loss': val_loss,
               'acc': acc,
               'tok_per_s': n_word/tot_time}
    LOGGER.info(f"validation finished in {int(tot_time)} seconds, "
                f"acc: {acc*100:.2f}")
    return val_log

@torch.no_grad()
def validate_sap(model, val_loader):
    LOGGER.info("start running SAP validation...")
    val_gloss, val_lloss, val_floss = 0, 0, 0
    n_gcorrect, n_lcorrect, n_fcorrect = 0, 0, 0
    n_data = 0
    batch_metrics = []
    st = time.time()
    for i, batch in enumerate(val_loader):
        global_logits, local_logits, fused_logits, global_act_labels, local_act_labels = \
            model(batch, task='sap', compute_loss=False)
        batch_metrics.append(torch.stack((
            F.cross_entropy(global_logits, global_act_labels, reduction='sum').double(),
            F.cross_entropy(local_logits, local_act_labels, reduction='sum').double(),
            F.cross_entropy(fused_logits, global_act_labels, reduction='sum').double(),
            torch.sum(torch.argmax(global_logits, 1) == global_act_labels).double(),
            torch.sum(torch.argmax(local_logits, 1) == local_act_labels).double(),
            torch.sum(torch.argmax(fused_logits, 1) == global_act_labels).double(),
        )))
        n_data += len(global_act_labels)

    if batch_metrics:
        for gloss, lloss, floss, gcorrect, lcorrect, fcorrect in \
                torch.stack(batch_metrics).cpu().tolist():
            val_gloss += gloss
            val_lloss += lloss
            val_floss += floss
            n_gcorrect += int(gcorrect)
            n_lcorrect += int(lcorrect)
            n_fcorrect += int(fcorrect)

    gathered = all_gather((n_data, val_gloss, val_lloss, val_floss,
                           n_gcorrect, n_lcorrect, n_fcorrect))
    n_data = sum(values[0] for values in gathered)
    val_gloss = sum(values[1] for values in gathered) / n_data
    val_lloss = sum(values[2] for values in gathered) / n_data
    val_floss = sum(values[3] for values in gathered) / n_data
    gacc = sum(values[4] for values in gathered) / n_data
    lacc = sum(values[5] for values in gathered) / n_data
    facc = sum(values[6] for values in gathered) / n_data
    
    tot_time = time.time()-st
    val_log = {'gloss': val_gloss, 'lloss': val_lloss, 'floss': val_floss,
               'gacc': gacc, 'lacc': lacc, 'facc': facc,
               'tok_per_s': n_data/tot_time}
    LOGGER.info(f"validation finished in {int(tot_time)} seconds, "
                f"gacc: {gacc*100:.2f}, lacc: {lacc*100:.2f}, facc: {facc*100:.2f}")
    return val_log


@torch.no_grad()
def validate_map(model, val_loader):
    LOGGER.info("start running MAP validation...")
    map_loss = 0.0
    n_values = 0
    criterion_mse = torch.nn.MSELoss(reduction='none')
    batch_losses = []
    st = time.time()
    for i, batch in enumerate(val_loader):
        map_logits, bev_detail_map = model(batch, task='map', compute_loss=False)
        map_loss_i = criterion_mse(map_logits.float(), bev_detail_map.float())
        batch_losses.append(map_loss_i.sum())
        n_values += map_loss_i.numel()

    if batch_losses:
        for batch_loss in torch.stack(batch_losses).cpu().tolist():
            map_loss += batch_loss
    gathered = all_gather((map_loss, n_values))
    acc = sum(values[0] for values in gathered) / sum(values[1] for values in gathered)
    tot_time = time.time()-st
    val_log = {'loss': acc}
             
    LOGGER.info(f"validation finished in {int(tot_time)} seconds, "
                f"MSE: {acc:.6f}")
    return val_log

@torch.no_grad()
def validate_sem(model, val_loader):
    if AUC is None:
        raise RuntimeError('The optional semantic-grid metrics module is unavailable')
    LOGGER.info("start running SEM validation...")
    val_loss = 0
    n_grid = 0
    outputs = []
    targets = []
    auc_metric = AUC(average='micro', task_type='binary')
    multilabel_metric = MultiLabelReport(id2label=ID2LABEL)
    st = time.time()
    for i, batch in enumerate(val_loader):
        sem_logits, sem_labels = model(batch, task='sem', compute_loss=False)
        outputs.append(sem_logits.cpu().detach())
        targets.append(sem_labels.cpu().detach())
        loss = F.binary_cross_entropy_with_logits(sem_logits, sem_labels, reduction='sum')
        val_loss += loss.detach().cpu().item()
        n_grid += sem_labels.size(0)
    
    outputs = sum(all_gather(outputs), []); outputs = torch.cat(outputs, dim=0)
    targets = sum(all_gather(targets), []); targets = torch.cat(targets, dim=0)
    auc_metric(logits=outputs, target=targets)
    auc = auc_metric.value()
    multilabel_metric(logits=outputs, target=targets)
    auc_str =multilabel_metric.value()

    val_loss = sum(all_gather(val_loss))
    n_grid = sum(all_gather(n_grid))
    tot_time = time.time()-st
    val_loss /= n_grid

    val_log = {'loss': val_loss,
               'auc': auc,
               'tok_per_s': n_grid/tot_time}
    LOGGER.info(f"validation finished in {int(tot_time)} seconds, "
                f"auc: {auc*100:.2f}")
    LOGGER.info(auc_str)

    return val_log

def build_args():
    parser = load_parser()

    opts = parse_with_config(parser)

    if os.path.exists(opts.output_dir) and os.listdir(opts.output_dir):
        LOGGER.warning(
            "Output directory ({}) already exists and is not empty.".format(
                opts.output_dir
            )
        )

    return opts

if __name__ == '__main__':
    args = build_args()
    main(args)
