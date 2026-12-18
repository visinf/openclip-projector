import math
import os
import pickle
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from helpers import factory, shards
from torch.nn import functional as F

from siglip_projector import ProjectionNetwork, load_projection_head, train
from siglip_projector.checkpoints import export_head


def arguments(root, pattern):
    return [
        "--shards",
        pattern,
        "--samples",
        "9",
        "--batch-size",
        "2",
        "--epochs",
        "2",
        "--warmup",
        "1",
        "--output",
        str(root / "train"),
        "--dim",
        "2",
    ]


def launch(n, *args):
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--max-restarts=0",
            f"--nproc-per-node={n}",
            str(Path(__file__).with_name("worker.py")),
            *args,
        ],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"},
        timeout=90,
        check=False,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("ranks", [2, 3, 4])
def test_global_gradients(ranks):
    result = launch(ranks, "gradients")
    assert result.returncode == 0, result.stderr


def test_empty_partition_stops_both_workers(tmp_path):
    result = launch(2, *arguments(tmp_path, shards(tmp_path, (1, 4))))
    assert result.returncode != 0 and "one full batch" in result.stderr
    pids = list((tmp_path / "train").glob("*.pid"))
    assert len(pids) == 2
    for path in pids:
        with pytest.raises(ProcessLookupError):
            os.kill(int(path.stem), 0)


@pytest.mark.parametrize("missing", ["png", "txt"])
def test_incomplete_pair(tmp_path, missing):
    args = train.parse_args(arguments(tmp_path, shards(tmp_path, missing=missing)))
    with pytest.raises(ValueError, match="didn't find"):
        train.run_training(args, factory)


def test_existing_later_checkpoint(tmp_path):
    args = train.parse_args(arguments(tmp_path, shards(tmp_path)))
    args.output.mkdir()
    existing = args.output / "epoch-2.pt"
    existing.write_bytes(b"preserve")
    with pytest.raises(FileExistsError, match="epoch-2.pt"):
        train.run_training(args, factory)
    assert not (args.output / "epoch-1.pt").exists()
    assert existing.read_bytes() == b"preserve"


def test_relational_loss():
    torch.manual_seed(1)
    x, y = torch.randn(2, 4, 7)
    x.requires_grad_()
    y.requires_grad_()
    a, b = F.normalize(torch.randn(2, 4, 3), dim=-1).requires_grad_().unbind()
    loss = train.relational_loss(a, b, x, y)
    aa, bb = F.normalize(x), F.normalize(y)
    expected = torch.stack(
        [
            (m @ n.T - u @ v.T).square().mean()
            for m, n, u, v in [(a, b, aa, bb), (a, a, aa, aa), (b, b, bb, bb)]
        ]
    ).mean()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert x.grad is None and y.grad is None


def test_optimizer_and_schedule():
    head = ProjectionNetwork(3, 2)
    opt = train.make_optimizer(head, 0.001)
    assert [len(g["params"]) for g in opt.param_groups] == [3, 3]
    for group in opt.param_groups:
        for p in group["params"]:
            assert group["weight_decay"] == (0.2 if p.ndim == 2 else 0)
    assert [train.learning_rate(i, 2, 4, 1) for i in range(4)] == pytest.approx([0.5, 1, 1, 0.5])


@pytest.mark.parametrize("ranks", [1, 2])
def test_training_and_resume(tmp_path, ranks):
    args = arguments(tmp_path, shards(tmp_path)) + ["--relational-weight", "2"]

    def run(cmd):
        if ranks == 1:
            train.run_training(train.parse_args(cmd), factory)
        else:
            result = launch(ranks, *cmd)
            assert result.returncode == 0, result.stderr

    run(args)
    saved = tmp_path / "train/epoch-1.pt"
    resume = tmp_path / "resume"
    run([*args, "--resume", str(saved), "--output", str(resume)])
    first = torch.load(saved, weights_only=True, map_location="cpu")
    assert first["step"] == math.ceil(9 / (2 * ranks))
    assert first["state_dict"]["logit_scale"].exp().item() == pytest.approx(100)
    assert first["state_dict"]["logit_bias"].item() == -5
    final = torch.load(resume / "epoch-2.pt", weights_only=True, map_location="cpu")
    original = torch.load(tmp_path / "train/epoch-2.pt", weights_only=True, map_location="cpu")
    assert final["step"] == 2 * first["step"]
    torch.testing.assert_close(final["state_dict"], original["state_dict"])
    assert not torch.equal(
        final["state_dict"]["projection.linear.weight"],
        first["state_dict"]["projection.linear.weight"],
    )
    output = tmp_path / "model.safetensors"
    export_head(resume / "epoch-2.pt", output)
    assert load_projection_head(output).linear.out_features == 2


def test_skip_and_resume_validation(tmp_path, monkeypatch):
    args = train.parse_args(arguments(tmp_path, shards(tmp_path)))
    args.workers = 2
    args.warmup = 12
    with pytest.raises(ValueError, match="Warmup"):
        train.run_training(args, factory)
    args.warmup = 1
    scales, rates = [], []
    loss = train.SigLipLoss.forward

    def record(self, image, text, scale, bias):
        scales.append(scale.item())
        return loss(self, image, text, scale, bias)

    monkeypatch.setattr(train.SigLipLoss, "forward", record)
    monkeypatch.setattr(
        torch.amp.GradScaler, "step", lambda _, opt: rates.append(opt.param_groups[0]["lr"])
    )
    train.run_training(args, factory)
    assert scales == pytest.approx([120] + [100] * 11)
    assert rates == pytest.approx([train.learning_rate(i, 1, 12, args.lr) for i in range(12)])
    args.resume = tmp_path / "train/epoch-1.pt"
    saved = torch.load(args.resume, map_location="cpu", weights_only=True)
    valid = args.resume
    args.resume = tmp_path / "invalid.pt"
    args.output = tmp_path / "resumed"
    for key, bad, message in [
        ("logit_bias", torch.tensor(float("nan")), "Invalid logit_bias"),
        ("logit_scale", torch.tensor(float("inf")), "Invalid logit_scale"),
        ("logit_scale", torch.ones(3), "Invalid logit_scale"),
        ("logit_scale", torch.ones((), dtype=torch.float64), "Invalid logit_scale"),
        ("logit_bias", None, "Invalid logit_bias"),
        ("projection.linear.weight", torch.full((2, 3), float("nan")), "Nonfinite"),
        ("projection.linear.bias", None, "exactly the six"),
        ("extra", torch.tensor(1.0), "exactly the six"),
    ]:
        state = saved["state_dict"].copy()
        if bad is None:
            del state[key]
        else:
            state[key] = bad
        torch.save({**saved, "state_dict": state}, args.resume)
        with pytest.raises(ValueError, match=message):
            train.run_training(args, factory)
    args.resume = valid
    args.seed += 1
    with pytest.raises(ValueError, match="configuration"):
        train.run_training(args, factory)
    args.resume = tmp_path / "invalid.pt"
    torch.save(Path("unsupported"), args.resume)
    with pytest.raises(pickle.UnpicklingError):
        train.run_training(args, factory)
