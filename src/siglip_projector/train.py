"""Train a single shared projection head on image and caption pairs."""

import argparse
import math
import os
import random
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import webdataset as wds
from open_clip.loss import SigLipLoss
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from . import teacher
from .checkpoints import _validate
from .projection import ProjectionNetwork

DISTRIBUTED_TIMEOUT = timedelta(minutes=5)


class Batches(IterableDataset):
    """Give every worker the same number of full batches from its own shard partition."""

    def __init__(self, shards, processor, batch_size, count, seed):
        self.shards = shards
        self.processor = processor
        self.batch_size = batch_size
        self.count = count
        self.seed = seed

    def __iter__(self):
        worker = get_worker_info()
        shards = self.shards if worker is None else self.shards[worker.id :: worker.num_workers]
        rng = random.Random(self.seed + (worker.id if worker else 0))
        stream = wds.DataPipeline(
            wds.SimpleShardList(shards),
            wds.tarfile_to_samples(),
            wds.shuffle(5000, initial=1000, rng=rng),
            wds.decode("pilrgb"),
            wds.to_tuple("jpg;jpeg;png;webp", "txt"),
            wds.batched(self.batch_size, partial=False, collation_fn=None),
        )
        remaining = self.count
        while remaining:
            start = remaining
            for batch in stream:
                images, texts = zip(*batch)
                yield (
                    teacher.images(self.processor, images),
                    teacher.captions(self.processor, texts),
                )
                remaining -= 1
                if not remaining:
                    return
            if remaining == start:
                raise ValueError(
                    "A worker cannot form one full batch. Check shards and batch size."
                )


def relational_loss(image, text, raw_image, raw_text):
    """Match local cross-modal and within-modal cosine similarities."""
    x = F.normalize(raw_image.detach(), dim=-1)
    y = F.normalize(raw_text.detach(), dim=-1)
    return (
        F.mse_loss(image @ text.T, x @ y.T)
        + F.mse_loss(image @ image.T, x @ x.T)
        + F.mse_loss(text @ text.T, y @ y.T)
    ) / 3


def learning_rate(step, warmup, total, peak):
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * (1 + math.cos(math.pi * (step - warmup) / (total - warmup))) / 2


def make_optimizer(head, lr):
    return torch.optim.AdamW(
        [
            {"params": [p for p in head.parameters() if p.ndim == 1], "weight_decay": 0.0},
            {"params": [p for p in head.parameters() if p.ndim == 2], "weight_decay": 0.2},
        ],
        lr=lr,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shards", required=True, help="Local tar paths, with optional brace expansion."
    )
    parser.add_argument(
        "--samples", required=True, type=int, help="Global samples requested per epoch."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32, help="Pairs per process.")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=10000)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--relational-weight", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args(argv)
    if min(args.samples, args.epochs, args.dim, args.batch_size) < 1 or args.workers < 0:
        parser.error("Use positive dimensions, counts and batch size, and nonnegative workers.")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Use a positive, finite learning rate.")
    if not math.isfinite(args.relational_weight) or args.relational_weight < 0:
        parser.error("Use a finite, nonnegative relational weight.")
    return args


def run_training(args, teacher_factory=teacher.load_teacher):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    device = torch.device("cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group(
            "nccl" if device.type == "cuda" else "gloo", timeout=DISTRIBUTED_TIMEOUT
        )
    try:
        _train(args, teacher_factory, rank, world, device)
    finally:
        if world > 1:
            dist.destroy_process_group()


def _train(args, teacher_factory, rank, world, device):
    workers = max(1, args.workers)
    per_worker = math.ceil(args.samples / (world * args.batch_size * workers))
    steps = per_worker * workers
    total = args.epochs * steps
    if not 0 <= args.warmup < total:
        raise ValueError(f"Warmup must be between 0 and {total - 1} steps.")
    shards = wds.shardlists.expand_urls(args.shards)
    if len(set(shards)) != len(shards) or len(shards) < workers * world:
        raise ValueError("Supply distinct shards, at least one per worker across all ranks.")
    if not all(Path(s).is_file() for s in shards):
        raise ValueError("All shards must be local files.")
    args.output.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        print(f"{steps} steps and {steps * world * args.batch_size} pairs per epoch.", flush=True)

    torch.manual_seed(args.seed)
    model, processor = teacher_factory()
    model = model.eval().requires_grad_(False).to(device)
    log_scale = model.logit_scale.detach().float().clone()
    bias = model.logit_bias.detach().float().clone()
    head = ProjectionNetwork(model.config.text_config.projection_size, args.dim).to(device)
    optimizer = make_optimizer(head, args.lr)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    config = {k: v for k, v in vars(args).items() if k not in {"output", "resume"}}
    config.update(world=world, amp=amp, teacher=teacher.MODEL, revision=teacher.REVISION)
    start = 0
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        start = saved["epoch"]
        if (
            saved["config"] != config
            or not 0 < start < args.epochs
            or saved["step"] != start * steps
        ):
            raise ValueError("Checkpoint configuration or epoch does not match this run.")
        state = saved["state_dict"]
        for key, target in (("logit_scale", log_scale), ("logit_bias", bias)):
            value = state.pop(key, None)
            if (
                not isinstance(value, torch.Tensor)
                or value.shape != target.shape
                or value.dtype != target.dtype
                or not torch.isfinite(value).all()
            ):
                raise ValueError(f"Invalid {key} in checkpoint.")
            target.copy_(value)
        _validate(state)
        head.load_state_dict({k.removeprefix("projection."): v for k, v in state.items()})
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])

    paths = [args.output / f"epoch-{n + 1}.pt" for n in range(start, args.epochs)]
    for path in paths:
        if path.exists():
            raise FileExistsError(path)

    network = DistributedDataParallel(head) if world > 1 else head
    criterion = SigLipLoss(rank=rank, world_size=world, dist_impl="bidir")
    for epoch, path in enumerate(paths, start):
        seed = args.seed + epoch
        ordered = shards.copy()
        random.Random(seed).shuffle(ordered)
        data = Batches(ordered[rank::world], processor, args.batch_size, per_worker, seed)
        loader = DataLoader(data, batch_size=None, num_workers=args.workers)
        running = torch.zeros((), device=device)
        for i, (images, captions) in enumerate(loader):
            step = epoch * steps + i
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step, args.warmup, total, args.lr)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                x = teacher.encode(model.get_image_features, images, device)
                y = teacher.encode(model.get_text_features, captions, device)
                projected = network(torch.cat([x, y]))
                image, text = F.normalize(projected, dim=-1).chunk(2)
                loss = criterion(image, text, log_scale.exp(), bias)
                if args.relational_weight:
                    loss = loss + args.relational_weight * relational_loss(image, text, x, y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at step {step}.")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            # Match OpenCLIP timing, including steps skipped by the gradient scaler.
            log_scale.clamp_(0, math.log(100))
            running += loss.detach()

        if world > 1:
            dist.all_reduce(running)
        if rank == 0:
            print(f"Epoch {epoch + 1} loss {running.item() / (steps * world):.6f}", flush=True)
            state = {"projection." + k: v for k, v in head.state_dict().items()}
            state.update(logit_scale=log_scale, logit_bias=bias)
            checkpoint = {
                "state_dict": state,
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch + 1,
                "step": (epoch + 1) * steps,
                "config": config,
            }
            if path.exists():
                raise FileExistsError(path)
            temp = path.with_suffix(".tmp")
            torch.save(checkpoint, temp)
            temp.replace(path)
        if world > 1:
            dist.barrier()


def main():
    run_training(parse_args())


if __name__ == "__main__":
    main()
