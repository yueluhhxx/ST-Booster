"""Synchronize one rollout's gradients without DDP forward hooks.

ST-Booster calls its policy network several times before one backward pass.
DDP's per-forward unused-parameter tracking can mark a conditional parameter
ready before an earlier call contributes its gradient.  This module performs
the same mean reduction after backward, including the semantics of an unused
parameter: a parameter unused on every rank keeps ``grad is None`` so AdamW
does not apply weight decay or advance its optimizer state for that parameter.
"""

from typing import Iterable, List, Optional

import torch
import torch.distributed as dist
from torch import nn


class ModuleForwardWrapper(nn.Module):
    """Keep ``module.*`` checkpoint keys and the usual ``.module`` accessor."""

    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


def average_gradients_after_backward(
    parameters: Iterable[nn.Parameter],
    *,
    process_group=None,
    bucket_bytes: int = 25 * 1024 * 1024,
) -> None:
    """Average gradients from one completed backward pass across ranks.

    All ranks must pass parameters in the same order and call this once before
    each optimizer step.  A local ``None`` is treated as zero when any other
    rank used that parameter.  Globally unused parameters remain ``None``.
    Dense gradients are reduced in deterministic buckets to avoid one network
    operation per model tensor.  For a single process, gradients are untouched.
    """
    if not isinstance(bucket_bytes, int) or bucket_bytes <= 0:
        raise ValueError("bucket_bytes must be a positive integer")
    params: List[nn.Parameter] = list(parameters)
    if not params:
        return
    if not dist.is_available() or not dist.is_initialized():
        if process_group is not None:
            raise RuntimeError("process_group requires initialized torch.distributed")
        return
    world_size = dist.get_world_size(group=process_group)
    if world_size == 1:
        return

    device = params[0].device
    if any(param.device != device for param in params):
        raise ValueError("all parameters must use the same device")
    if any(param.grad is not None and param.grad.is_sparse for param in params):
        raise ValueError("sparse gradients are not supported")
    if any(param.grad is not None and param.grad.dtype != param.dtype for param in params):
        raise ValueError("gradient dtype must match parameter dtype")

    local_used = torch.tensor(
        [param.grad is not None for param in params],
        dtype=torch.int32,
        device=device,
    )
    dist.all_reduce(local_used, op=dist.ReduceOp.SUM, group=process_group)
    globally_used = local_used.tolist()

    def reduce_bucket(indices: List[int]) -> None:
        if not indices:
            return
        pieces = [
            params[index].grad.detach().reshape(-1)
            if params[index].grad is not None
            else torch.zeros_like(params[index]).reshape(-1)
            for index in indices
        ]
        flat = torch.cat(pieces)
        dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=process_group)
        flat.div_(world_size)
        offset = 0
        for index in indices:
            param = params[index]
            length = param.numel()
            value = flat[offset:offset + length].view_as(param)
            if param.grad is None:
                param.grad = value.clone()
            else:
                param.grad.copy_(value)
            offset += length

    bucket: List[int] = []
    bucket_dtype: Optional[torch.dtype] = None
    bucket_size = 0
    for index, param in enumerate(params):
        if globally_used[index] == 0:
            # This is the common case for heads used only in offline tasks.
            # Preserve AdamW's no-update behavior for them.
            param.grad = None
            continue
        size = param.numel() * param.element_size()
        if bucket and (param.dtype != bucket_dtype or bucket_size + size > bucket_bytes):
            reduce_bucket(bucket)
            bucket = []
            bucket_size = 0
        bucket.append(index)
        bucket_dtype = param.dtype
        bucket_size += size
    reduce_bucket(bucket)
