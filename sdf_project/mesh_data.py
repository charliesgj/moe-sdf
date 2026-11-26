"""Triangle-mesh preparation, deterministic samples, and saved data access."""
import json
from pathlib import Path
import numpy as np
import torch
import trimesh
from .journal import sha256


def normalized_mesh(path, extent=0.8):
    """Merge identical vertices, require a closed single component, uniformly scale.

    No hole filling, decimation, vertex smoothing, or winding repair is applied.
    A globally inverted but consistently wound surface is explicitly flipped.
    Self-intersection freedom needs dataset metadata or a separate robust checker;
    watertightness alone does not establish it.
    """
    if not 0 < extent < 1:
        raise ValueError("extent must be in (0,1)")
    mesh = trimesh.load_mesh(path, process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError("Expected one triangle mesh, not a scene")
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError("Mesh is empty or has nonfinite coordinates")
    raw_vertices, raw_faces = len(mesh.vertices), len(mesh.faces)
    mesh.merge_vertices()
    mesh.remove_unreferenced_vertices()
    if not mesh.is_watertight or not mesh.is_winding_consistent:
        raise ValueError("Initial experiment requires watertight, consistently wound geometry")
    if mesh.body_count != 1:
        raise ValueError("Initial experiment requires one connected component")
    center = mesh.bounds.mean(0)
    longest = float(np.ptp(mesh.vertices, axis=0).max())
    if longest <= 0:
        raise ValueError("Mesh has zero extent")
    scale = 2 * extent / longest
    mesh.vertices = (mesh.vertices - center) * scale
    if np.min(mesh.area_faces) <= 1e-14:
        raise ValueError("Mesh has degenerate or numerically tiny faces")
    if len(np.unique(np.sort(mesh.faces, axis=1), axis=0)) != len(mesh.faces):
        raise ValueError("Mesh has duplicate faces")
    flipped = bool(mesh.volume < 0)
    if flipped:
        mesh.invert()
    if mesh.volume <= 1e-12:
        raise ValueError("Mesh does not enclose a positive, non-negligible volume")
    metadata = {"source_path": str(Path(path).resolve()), "source_sha256": sha256(path),
                "raw_vertices": raw_vertices, "raw_faces": raw_faces,
                "vertices": len(mesh.vertices), "faces": len(mesh.faces),
                "watertight": bool(mesh.is_watertight),
                "winding_consistent": bool(mesh.is_winding_consistent),
                "connected_components": int(mesh.body_count),
                "euler_number": int(mesh.euler_number),
                "flipped_global_orientation": flipped,
                "self_intersections_independently_checked": False,
                "normalization": {"world_center": center.tolist(),
                                  "world_to_normalized_scale": scale,
                                  "largest_axis_half_extent": extent},
                "normalized_volume": float(mesh.volume)}
    return mesh, metadata


def sample_surface(mesh, n, rng):
    """Sample proportional to triangle area, then uniformly inside each triangle."""
    face = rng.choice(len(mesh.faces), size=n, p=mesh.area_faces / mesh.area)
    uv = rng.random((n, 2))
    root = np.sqrt(uv[:, 0])
    triangle = mesh.triangles[face]
    p = ((1-root)[:, None] * triangle[:, 0]
         + (root * (1-uv[:, 1]))[:, None] * triangle[:, 1]
         + (root * uv[:, 1])[:, None] * triangle[:, 2])
    return p.astype(np.float32), mesh.face_normals[face].astype(np.float32)


def signed_distance(mesh, x, batch=512):
    """True nearest-triangle distance, with our NEGATIVE-inside convention.

    Trimesh's convention is positive inside, so its output is negated here.
    Numerical boundary tolerance and ray/sign robustness remain library limits.
    """
    return np.concatenate([
        -trimesh.proximity.signed_distance(mesh, x[start:start+batch])
        for start in range(0, len(x), batch)
    ]).astype(np.float32)


def sample_queries(mesh, n, rng, distribution="mixed", near_std=0.05):
    if distribution == "uniform":
        return rng.uniform(-1, 1, size=(n, 3)).astype(np.float32)
    if distribution == "near":
        p, _ = sample_surface(mesh, n, rng)
        return (p + rng.normal(0, near_std, size=(n, 3))).astype(np.float32)
    if distribution != "mixed":
        raise ValueError(distribution)
    return np.concatenate([sample_queries(mesh, n//2, rng, "uniform", near_std),
        sample_queries(mesh, n-n//2, rng, "near", near_std)])


def check_signs(mesh):
    rng = np.random.default_rng(441)
    p, n = sample_surface(mesh, 256, rng)
    outward = signed_distance(mesh, p + 1e-4*n)
    inward = signed_distance(mesh, p - 1e-4*n)
    boundary = signed_distance(mesh, p)
    results = {"outward_positive_fraction": float((outward > 0).mean()),
               "inward_negative_fraction": float((inward < 0).mean()),
               "surface_max_abs_sdf": float(np.abs(boundary).max())}
    if min(results["outward_positive_fraction"], results["inward_negative_fraction"]) < .98:
        raise ValueError(f"Normal-offset sign sanity check failed: {results}")
    if results["surface_max_abs_sdf"] > 1e-5:
        raise ValueError(f"Surface distance sanity check failed: {results}")
    return results


class PreparedMesh:
    def __init__(self, directory, expected_hash=None, mode="all"):
        if mode not in {"all", "train", "evaluation"}:
            raise ValueError("Data mode must be all, train, or evaluation")
        self.directory = Path(directory)
        self.metadata = json.loads((self.directory / "metadata.json").read_text())
        samples_path = self.directory / "samples.npz"
        actual_hash = sha256(samples_path)
        recorded_hash = self.metadata["samples_sha256"]
        if actual_hash != recorded_hash or (expected_hash and actual_hash != expected_hash):
            raise ValueError("Prepared sample checksum differs from the recorded dataset")
        self.samples_sha256 = actual_hash
        with np.load(samples_path, allow_pickle=False) as values:
            training_keys = {"train_x", "train_sdf", "validation_x", "validation_sdf", "train_p", "train_n"}
            self.arrays = {key: np.array(values[key]) for key in values.files
                          if mode == "all" or (mode == "train" and key in training_keys)
                          or (mode == "evaluation" and key.startswith("test_"))}
        if sha256(self.directory / "mesh.npz") != self.metadata["mesh_sha256"]:
            raise ValueError("Prepared mesh checksum differs from the recorded mesh")

    def tensor(self, name):
        return torch.from_numpy(self.arrays[name])

    def batch(self, name, count, generator):
        indices = torch.randint(len(self.arrays[name]), (count,), generator=generator)
        return self.tensor(name)[indices]

    def queries(self, count, generator):
        indices = torch.randint(len(self.arrays["train_x"]), (count,), generator=generator)
        return self.tensor("train_x")[indices], self.tensor("train_sdf")[indices]

    def surface(self, count, generator):
        indices = torch.randint(len(self.arrays["train_p"]), (count,), generator=generator)
        return self.tensor("train_p")[indices], self.tensor("train_n")[indices]

    def mesh(self):
        with np.load(self.directory / "mesh.npz", allow_pickle=False) as values:
            return trimesh.Trimesh(vertices=values["vertices"], faces=values["faces"], process=False)

    def anchor_indices(self, count, seed, method="fps", candidates=4096, normal_weight=.2):
        """Return indices in train_p, using only the shared training candidate pool."""
        from .geometry import farthest_point_indices, geometry_aware_farthest_point_indices
        if candidates < 1 or count < 1:
            raise ValueError("Candidate limit and expert count must be positive")
        generator = torch.Generator().manual_seed(seed)
        ids = torch.randperm(len(self.arrays["train_p"]), generator=generator)[:candidates]
        if count > len(ids):
            raise ValueError("Not enough training surface candidates for the expert count")
        points, normals = self.tensor("train_p")[ids], self.tensor("train_n")[ids]
        if method == "fps":
            selected = farthest_point_indices(points, count)
        elif method == "random":
            selected = torch.randperm(len(points), generator=generator)[:count]
        elif method == "geometry-fps":
            selected = geometry_aware_farthest_point_indices(points, normals, count, normal_weight)
        else:
            raise ValueError(f"Unknown anchor method: {method}")
        return ids[selected]

    def anchors(self, count, seed, method="fps", candidates=4096, normal_weight=.2):
        indices = self.anchor_indices(count, seed, method, candidates, normal_weight)
        return self.tensor("train_p")[indices], self.tensor("train_n")[indices]
