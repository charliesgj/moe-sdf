"""Sample-based spatial and normal-aware coverage of a fixed anchor set."""
import math
import torch


@torch.inference_mode()
def anchor_coverage(points, normals, anchors, anchor_normals, normal_weight=.2):
    """Measure coverage on explicitly supplied surface samples, never select anchors.

    Spatial nearest-anchor normal angle and nearest joint-feature distance are
    separate diagnostics. All distances use the input position units.
    """
    if not math.isfinite(normal_weight) or normal_weight < 0:
        raise ValueError("Normal weight must be finite and nonnegative")
    for position, normal in ((points, normals), (anchors, anchor_normals)):
        if position.ndim != 2 or position.shape[-1] != 3 or normal.shape != position.shape or len(position) == 0:
            raise ValueError("Nonempty matching [N,3] points and normals required")
        if not torch.is_floating_point(position) or not torch.is_floating_point(normal):
            raise ValueError("Coverage inputs must be floating point")
        if not torch.isfinite(position).all() or not torch.isfinite(normal).all():
            raise ValueError("Coverage inputs must be finite")
        if torch.any(normal.norm(dim=-1) <= 1e-12):
            raise ValueError("Coverage normals must be nonzero")
    if len({tensor.device for tensor in (points, normals, anchors, anchor_normals)}) != 1:
        raise ValueError("Coverage inputs must be on the same device")
    unit = torch.nn.functional.normalize(normals, dim=-1)
    anchor_unit = torch.nn.functional.normalize(anchor_normals, dim=-1)
    spatial, joint, angles = [], [], []
    for start in range(0, len(points), 1024):
        x, n = points[start:start+1024], unit[start:start+1024]
        distance2 = (x[:, None] - anchors).square().sum(-1)
        nearest2, nearest_id = distance2.min(-1)
        normal_distance2 = (n[:, None] - anchor_unit).square().sum(-1)
        spatial.append(nearest2.sqrt())
        joint.append((distance2 + normal_weight**2 * normal_distance2).min(-1).values.sqrt())
        cosine = (n * anchor_unit[nearest_id]).sum(-1).clamp(-1, 1)
        angles.append(torch.rad2deg(cosine.acos()))
    result = {"surface_samples": len(points), "anchors": len(anchors), "normal_weight": normal_weight,
              "joint_distance_definition": "sqrt(position_distance_squared + normal_weight^2 * unit_normal_distance_squared)"}
    for prefix, parts in (("euclidean", spatial), ("joint", joint), ("nearest_spatial_normal_angle_degrees", angles)):
        values = torch.cat(parts)
        result[f"{prefix}_mean"] = values.mean().item()
        result[f"{prefix}_p95"] = values.quantile(.95).item()
        result[f"{prefix}_max"] = values.max().item()
    return result
