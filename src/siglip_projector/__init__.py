"""Shared image and text projection for SigLIP2 embeddings."""

from .checkpoints import load_projection_head
from .projection import ProjectionNetwork

__all__ = ["ProjectionNetwork", "load_projection_head"]
