"""Exact sphere labels, sampling, and representative surface points."""
import math
import torch
from torch import Tensor


def sphere_sdf(x: Tensor, radius: float = 0.6) -> Tensor:
    """Negative inside, positive outside. Shape [B, 3] -> [B]."""
    return x.norm(dim=-1) - radius


def surface_points(n: int, radius: float, generator: torch.Generator):
    directions = torch.randn(n, 3, generator=generator)
    normals = torch.nn.functional.normalize(directions, dim=-1)
    return radius * normals, normals


def query_points(n: int, radius: float, generator: torch.Generator,
                 distribution: str = "mixed") -> Tensor:
    """CPU RNG makes the same stream available on any training device."""
    if distribution == "uniform":
        return 2 * torch.rand(n, 3, generator=generator) - 1
    if distribution == "near":
        _, normals = surface_points(n, radius, generator)
        radial = (radius + 0.1 * torch.randn(n, 1, generator=generator)).clamp_min(0.01)
        return normals * radial
    if distribution != "mixed":
        raise ValueError(f"Unknown distribution: {distribution}")
    # Half uniform in [-1,1]^3, half near the surface; label both exactly.
    n_uniform = n // 2
    return torch.cat([
        query_points(n_uniform, radius, generator, "uniform"),
        query_points(n - n_uniform, radius, generator, "near"),
    ])


def farthest_point_indices(points: Tensor, k: int) -> Tensor:
    """Greedy FPS, O(N*K). Fixed first point; distinct indices even on ties."""
    if not 1 <= k <= len(points):
        raise ValueError("Require 1 <= number of anchors <= candidate count")
    selected = torch.empty(k, dtype=torch.long, device=points.device)
    min_dist2 = torch.full((len(points),), float("inf"), device=points.device)
    chosen = torch.zeros(len(points), dtype=torch.bool, device=points.device)
    index = 0
    for j in range(k):
        selected[j] = index
        chosen[index] = True
        dist2 = (points - points[index]).square().sum(-1)
        min_dist2 = torch.minimum(min_dist2, dist2)
        index = int(min_dist2.masked_fill(chosen, -1).argmax())
    return selected


def geometry_aware_farthest_point_indices(points: Tensor, normals: Tensor, k: int,
                                         normal_weight: float = .2) -> Tensor:
    """FPS in [position, weight * unit normal] space; fixed first candidate.

    Weight has position units. This normal-aware heuristic uses outward normals,
    not a curvature estimate. Weight zero recovers spatial FPS exactly.
    """
    if not math.isfinite(normal_weight) or normal_weight < 0:
        raise ValueError("Normal weight must be finite and nonnegative")
    if points.ndim != 2 or points.shape[-1] != 3 or normals.shape != points.shape:
        raise ValueError("Points and normals must have matching [N,3] shapes")
    if not torch.is_floating_point(points) or not torch.is_floating_point(normals):
        raise ValueError("Points and normals must be floating point")
    if points.device != normals.device:
        raise ValueError("Points and normals must be on the same device")
    if not torch.isfinite(points).all() or not torch.isfinite(normals).all():
        raise ValueError("Points and normals must be finite")
    if torch.any(normals.norm(dim=-1) <= 1e-12):
        raise ValueError("Normals must be nonzero")
    if normal_weight == 0:
        return farthest_point_indices(points, k)
    unit_normals = torch.nn.functional.normalize(normals, dim=-1)
    features = torch.cat([points, normal_weight * unit_normals], dim=-1)
    return farthest_point_indices(features, k)


def make_anchors(k: int, radius: float, seed: int, method: str = "fps", normal_weight: float = .2):
    generator = torch.Generator().manual_seed(seed)
    points, normals = surface_points(max(1024, k), radius, generator)
    if method == "fps":
        indices = farthest_point_indices(points, k)
    elif method == "random":
        indices = torch.randperm(len(points), generator=generator)[:k]
    elif method == "geometry-fps":
        indices = geometry_aware_farthest_point_indices(points, normals, k, normal_weight)
    else:
        raise ValueError(f"Unknown anchor method: {method}")
    return points[indices], normals[indices]
