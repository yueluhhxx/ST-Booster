"""Two-rank CPU checks for dynamic unused gradients and checkpoint keys."""

import os
import tempfile
import unittest
from multiprocessing import get_context

import torch
import torch.distributed as dist
from torch import nn

from vlnce_baselines.common.manual_grad_sync import (
    ModuleForwardWrapper,
    average_gradients_after_backward,
)


class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.tensor([1.0]))
        self.b = nn.Parameter(torch.tensor([2.0]))
        self.offline_only = nn.Parameter(torch.tensor([3.0]))

    def forward(self, use_a):
        return self.a if use_a else self.b


def _worker(rank, init_file, output_queue):
    dist.init_process_group(
        "gloo", init_method="file://" + init_file, rank=rank, world_size=2
    )
    try:
        policy = ModuleForwardWrapper(TinyPolicy())
        optimizer = torch.optim.AdamW(policy.parameters(), lr=0.1, weight_decay=0.1)
        if rank == 0:
            (2.0 * policy(True)).sum().backward()
        else:
            (6.0 * policy(False)).sum().backward()
        average_gradients_after_backward(policy.parameters(), bucket_bytes=4)
        gradients = [
            None if p.grad is None else float(p.grad.item())
            for p in policy.parameters()
        ]
        before_offline = policy.module.offline_only.detach().clone()
        optimizer.step()
        unchanged_offline = torch.equal(before_offline, policy.module.offline_only)

        optimizer.zero_grad(set_to_none=True)
        # The next iteration uses the opposite conditional branch on each
        # rank, so the global used set is stable but local usage changes.
        if rank == 0:
            (4.0 * policy(False)).sum().backward()
        else:
            (8.0 * policy(True)).sum().backward()
        average_gradients_after_backward(policy.parameters(), bucket_bytes=128)
        next_gradients = [
            None if p.grad is None else float(p.grad.item())
            for p in policy.parameters()
        ]
        output_queue.put((rank, gradients, unchanged_offline, next_gradients))
    finally:
        dist.destroy_process_group()


class ManualGradientSyncTest(unittest.TestCase):
    def test_wrapper_keeps_module_checkpoint_key(self):
        policy = ModuleForwardWrapper(TinyPolicy())
        self.assertEqual(
            list(policy.state_dict()),
            ["module.a", "module.b", "module.offline_only"],
        )

    def test_two_rank_dynamic_usage_and_global_unused_adamw(self):
        context = get_context("spawn")
        with tempfile.TemporaryDirectory() as directory:
            init_file = os.path.join(directory, "gloo_init")
            queue = context.Queue()
            processes = [
                context.Process(target=_worker, args=(rank, init_file, queue))
                for rank in range(2)
            ]
            for process in processes:
                process.start()
            try:
                results = [queue.get(timeout=60) for _ in processes]
            finally:
                for process in processes:
                    process.join(timeout=60)
                    if process.is_alive():
                        process.terminate()
                        process.join(timeout=10)
            self.assertTrue(all(process.exitcode == 0 for process in processes))
        for rank, gradients, unchanged_offline, next_gradients in results:
            self.assertIn(rank, (0, 1))
            self.assertEqual(gradients, [1.0, 3.0, None])
            self.assertTrue(unchanged_offline)
            self.assertEqual(next_gradients, [4.0, 2.0, None])

    def test_local_no_distributed_context_is_noop(self):
        policy = TinyPolicy()
        (5.0 * policy(True)).sum().backward()
        average_gradients_after_backward(policy.parameters())
        self.assertEqual(float(policy.a.grad.item()), 5.0)
        self.assertIsNone(policy.b.grad)
        with self.assertRaisesRegex(ValueError, "bucket_bytes"):
            average_gradients_after_backward(policy.parameters(), bucket_bytes=0)


if __name__ == "__main__":
    unittest.main()
