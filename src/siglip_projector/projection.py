"""The same weights apply to pooled vectors and to individual dense tokens."""

from torch import Tensor, nn
from torch.nn import functional as F


class ProjectionNetwork(nn.Module):
    """Add a learned linear shortcut to a two-layer MLP on the last axis."""

    def __init__(self, input_dim: int = 1152, output_dim: int = 128, hidden_dim: int | None = None):
        super().__init__()
        hidden_dim = 4 * input_dim if hidden_dim is None else hidden_dim
        if min(input_dim, hidden_dim, output_dim) < 1:
            raise ValueError("All layer dimensions must be positive.")
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x: Tensor) -> Tensor:
        """Return unnormalized outputs of shape (..., output_dim)."""
        return self.mlp(x) + self.linear(x)

    def project(self, x: Tensor) -> Tensor:
        """Project unnormalized embeddings and normalize each result for cosine scoring."""
        return F.normalize(self(x), dim=-1)
