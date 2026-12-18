"""Convert local training checkpoints and load standalone projection weights."""

import argparse
from collections.abc import Mapping
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .projection import ProjectionNetwork


def _validate(state):
    layers = ("linear", "mlp.0", "mlp.2")
    keys = {f"projection.{layer}.{part}" for layer in layers for part in ("weight", "bias")}
    if set(state) != keys:
        raise ValueError("Expected exactly the six projection weights and biases.")
    for name, value in state.items():
        if not isinstance(value, torch.Tensor) or value.dtype != torch.float32:
            raise ValueError(f"Expected a float32 tensor for {name}.")
        if not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite values in {name}.")

    shortcut = state["projection.linear.weight"]
    first = state["projection.mlp.0.weight"]
    if shortcut.ndim != 2 or first.ndim != 2:
        raise ValueError("Expected two-dimensional weights.")
    out_dim, in_dim = shortcut.shape
    hidden = first.shape[0]
    if min(in_dim, hidden, out_dim) < 1:
        raise ValueError("Empty projection layer.")
    for layer, rows, cols in zip(layers, (out_dim, hidden, out_dim), (in_dim, in_dim, hidden)):
        prefix = f"projection.{layer}"
        if state[prefix + ".weight"].shape != (rows, cols) or state[prefix + ".bias"].shape != (
            rows,
        ):
            raise ValueError(f"Inconsistent shape for {layer}.")
    return in_dim, out_dim, hidden


def load_projection_head(path, *, device="cpu", expected_output_dim=None) -> ProjectionNetwork:
    """Load a local Safetensors file without contacting a model service."""
    state = load_file(str(path), device="cpu")
    in_dim, out_dim, hidden = _validate(state)
    if expected_output_dim is not None and out_dim != expected_output_dim:
        raise ValueError(f"Expected {expected_output_dim} output dimensions, found {out_dim}.")
    head = ProjectionNetwork(in_dim, out_dim, hidden)
    head.load_state_dict({k.removeprefix("projection."): v for k, v in state.items()})
    return head.requires_grad_(False).to(device).eval()


def export_head(source: Path, destination: Path) -> None:
    """Extract only the shared head from a trusted local training checkpoint."""
    if destination.suffix != ".safetensors" or destination.exists():
        raise ValueError("Choose a new .safetensors output path.")
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise TypeError("Expected a checkpoint mapping.")
    state = checkpoint.get("state_dict", checkpoint)
    if not isinstance(state, Mapping):
        raise TypeError("Expected a state dictionary.")
    tensors = {}
    for key, value in state.items():
        if not isinstance(key, str):
            raise TypeError("Expected string tensor names.")
        key = key.removeprefix("module.")
        if key in tensors:
            raise ValueError(f"Duplicate key {key}.")
        tensors[key] = value
    for key in ("logit_scale", "logit_bias"):
        tensors.pop(key, None)
    _validate(tensors)
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(destination))


def main():
    parser = argparse.ArgumentParser(description=export_head.__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export_head(args.source, args.destination)
