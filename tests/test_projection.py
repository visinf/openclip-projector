import hashlib
import json
from importlib.resources import files
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from siglip_projector import ProjectionNetwork, load_projection_head
from siglip_projector.checkpoints import export_head


def weights():
    return {"projection." + k: v for k, v in ProjectionNetwork(5, 3).state_dict().items()}


def test_shared_head():
    head = ProjectionNetwork(5, 3)
    assert head.mlp[0].out_features == 20
    x = torch.randn(2, 6, 5)
    raw = head.mlp(x) + head.linear(x)
    torch.testing.assert_close(head(x), raw)
    torch.testing.assert_close(head.project(x), F.normalize(raw, dim=-1))
    torch.testing.assert_close(head.project(x[:, 0]), head.project(x)[:, 0])
    assert head.project(x).shape == (2, 6, 3)
    with pytest.raises(ValueError):
        ProjectionNetwork(hidden_dim=0)


@pytest.mark.parametrize("wrapped", [True, False])
def test_export(tmp_path, wrapped):
    source, dest = tmp_path / "source.pt", tmp_path / "head.safetensors"
    original = weights()
    state = {"module." + k: v for k, v in original.items()} if wrapped else original.copy()
    state.update(logit_scale=torch.tensor(4.0), logit_bias=torch.tensor(-1.0))
    torch.save({"state_dict": state, "optimizer": {}} if wrapped else state, source)
    export_head(source, dest)
    result = load_file(dest)
    assert result.keys() == original.keys()
    assert all(torch.equal(t, result[k]) for k, t in original.items())
    head = load_projection_head(dest, expected_output_dim=3)
    assert not head.training and not any(p.requires_grad for p in head.parameters())
    assert head.linear.in_features == 5
    with pytest.raises(ValueError):
        load_projection_head(dest, expected_output_dim=4)
    with pytest.raises(ValueError):
        export_head(source, dest)


def test_bad_files(tmp_path):
    state = weights()
    src = tmp_path / "old.pt"
    path = tmp_path / "bad.safetensors"
    key = "projection.linear.bias"
    torch.save({**state, "module." + key: state[key]}, src)
    with pytest.raises(ValueError, match="Duplicate"):
        export_head(src, path)
    for change in [
        {key: torch.ones(2)},
        {key: torch.zeros(3).half()},
        {key: torch.full((3,), float("nan"))},
        {"other": torch.ones(1)},
    ]:
        save_file({**state, **change}, path)
        with pytest.raises(ValueError):
            load_projection_head(path)
    state.pop(key)
    save_file(state, path)
    with pytest.raises(ValueError):
        load_projection_head(path)


def test_repository_checkpoints():
    folder = Path(__file__).resolve().parents[1] / "checkpoints"
    manifest = json.loads(files("siglip_projector").joinpath("weights.json").read_text())
    assert set(manifest["heads"]) == {"64", "128", "256"}
    for width, item in manifest["heads"].items():
        assert item["filename"] == f"siglip2-projector-{width}.safetensors"
        path = folder / item["filename"]
        assert path.stat().st_size == item["bytes"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]
        head = load_projection_head(path, expected_output_dim=int(width))
        assert head.linear.in_features == manifest["input_dim"]
        assert head.mlp[0].out_features == manifest["hidden_dim"]
