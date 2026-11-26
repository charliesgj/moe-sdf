"""Exact regrouping for a chosen positive finite-feature kernel, not softmax.

This small algebra demo handles tangent planes. It does NOT make the independent
query-dependent MLP residuals in DistanceMoE constant-time in K.
"""
from dataclasses import dataclass
import torch
from torch import Tensor


@dataclass
class PlaneCache:
    A: Tensor  # [m,3]
    b: Tensor  # [m]
    z: Tensor  # [m]


def precompute(phi_keys: Tensor, points: Tensor, normals: Tensor) -> PlaneCache:
    """Keys must be nonnegative, with a strictly positive denominator at queries."""
    return PlaneCache(A=phi_keys.T @ normals,
                      b=phi_keys.T @ (normals * points).sum(-1),
                      z=phi_keys.sum(0))


def cached_planes(phi_queries: Tensor, x: Tensor, cache: PlaneCache) -> Tensor:
    denominator = phi_queries @ cache.z
    if torch.any(denominator <= 0):
        raise ValueError("Kernel normalization must be positive")
    numerator = ((phi_queries @ cache.A) * x).sum(-1) - phi_queries @ cache.b
    return numerator / denominator


def dense_planes(phi_queries: Tensor, phi_keys: Tensor, x: Tensor,
                 points: Tensor, normals: Tensor) -> Tensor:
    kernel = phi_queries @ phi_keys.T
    weights = kernel / kernel.sum(-1, keepdim=True)
    plane = ((x[:, None, :] - points[None, :, :]) * normals).sum(-1)
    return (weights * plane).sum(-1)


def main():
    torch.manual_seed(17)
    x, points = torch.randn(37, 3, dtype=torch.float64), torch.randn(51, 3, dtype=torch.float64)
    normals = torch.nn.functional.normalize(points, dim=-1)
    # ELU+1 gives a positive feature map; this chooses a DIFFERENT kernel.
    projection = torch.randn(3, 12, dtype=torch.float64)
    phi_q = torch.nn.functional.elu(x @ projection) + 1
    phi_k = torch.nn.functional.elu(points @ projection) + 1
    cache = precompute(phi_k, points, normals)
    dense = dense_planes(phi_q, phi_k, x, points, normals)
    cached = cached_planes(phi_q, x, cache)
    torch.testing.assert_close(cached, dense, atol=1e-12, rtol=1e-12)
    print(f"Dense vs cached positive-kernel tangent planes: max error {(dense-cached).abs().max().item():.3e}")
    print("Exact regrouping for this kernel; no claim of equality to Gaussian/softmax attention.")


if __name__ == "__main__":
    main()
