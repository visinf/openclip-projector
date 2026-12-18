"""Run under torchrun to exercise data splitting, resume and feature exchange."""

import copy
import os
import sys
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from helpers import factory
from open_clip.loss import SigLipLoss
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from siglip_projector import ProjectionNetwork, train


def check_gradients():
    dist.init_process_group("gloo", timeout=timedelta(seconds=30))
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(42)
    head = ProjectionNetwork(5, 3).double()
    reference = copy.deepcopy(head)
    network = DistributedDataParallel(head)
    x, y = torch.randn(2, world * 3, 5, dtype=torch.float64)
    scale, bias = torch.tensor(4.0), torch.tensor(-2.0)
    local_x, local_y = x.chunk(world)[rank], y.chunk(world)[rank]
    image, text = F.normalize(network(torch.cat([local_x, local_y])), dim=-1).chunk(2)
    loss = SigLipLoss(rank=rank, world_size=world)(image, text, scale, bias)
    (loss + 2 * train.relational_loss(image, text, local_x, local_y)).backward()

    # The reference keeps both modalities attached across the full global batch.
    a, b = reference.project(x), reference.project(y)
    signs = 2 * torch.eye(len(a)) - 1
    global_loss = -F.logsigmoid(signs * (scale * a @ b.T + bias)).sum() / len(a)
    terms = [train.relational_loss(*part) for part in zip(*(v.chunk(world) for v in (a, b, x, y)))]
    (global_loss + 2 * sum(terms) / world).backward()
    for p, expected in zip(head.parameters(), reference.parameters()):
        torch.testing.assert_close(p.grad, expected.grad, atol=1e-8, rtol=1e-6)
    dist.destroy_process_group()


if __name__ == "__main__":
    if sys.argv[1] == "gradients":
        check_gradients()
    else:
        args = train.parse_args()
        Path(args.output).mkdir(parents=True, exist_ok=True)
        (args.output / f"{os.getpid()}.pid").touch()
        train.DISTRIBUTED_TIMEOUT = timedelta(seconds=20)
        train.run_training(args, factory)
