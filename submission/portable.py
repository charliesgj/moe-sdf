"""Compare reconstructed geometry in normalized coordinates on a fixed grid."""

from math import isclose

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial import cKDTree


def topology(mesh):
    return dict(
        watertight=bool(mesh.is_watertight),
        components=int(mesh.body_count),
        euler=int(mesh.euler_number),
        consistently_wound=bool(mesh.is_winding_consistent),
    )


def oriented_faces(faces):
    """Canonical order that preserves the three directed edges of each triangle."""
    faces = np.asarray(faces)
    first = faces.argmin(axis=1)
    oriented = np.take_along_axis(faces, (first[:, None] + np.arange(3)) % 3, axis=1)
    return oriented[np.lexsort(oriented.T[::-1])]


def compare_mesh(reference, actual, resolution=128):
    """Require the same oriented triangulation, allowing small vertex movement."""
    if resolution < 2:
        raise ValueError("resolution must be at least two")
    ref, new = np.asarray(reference.vertices), np.asarray(actual.vertices)
    if ref.shape != new.shape or reference.faces.shape != actual.faces.shape or not ref.size:
        raise ValueError("Different vertex or face counts")
    if not np.isfinite(new).all() or not np.isfinite(ref).all():
        raise ValueError("Nonfinite vertex coordinates")
    # 1/100 of one voxel edge. With corresponding triangles the vertex bound
    # also bounds the surface displacement at any fixed barycentric coordinates.
    tolerance = 0.01 * 2 / (resolution - 1)
    ordered_distances = np.linalg.norm(ref - new, axis=1)
    same_indices = np.array_equal(reference.faces, actual.faces) or np.array_equal(
        oriented_faces(reference.faces), oriented_faces(actual.faces)
    )
    if same_indices and ordered_distances.max() <= tolerance:
        displacement = ordered_distances
    else:
        reference_tree = cKDTree(ref)
        displacement, mapping = reference_tree.query(new)
        if len(np.unique(mapping)) != len(ref):
            # Two close vertices can share a nearest reference vertex. Resolve
            # such collisions within the tolerance, then verify every oriented face.
            edges = cKDTree(new).sparse_distance_matrix(
                reference_tree, tolerance, output_type="coo_matrix"
            )
            new_degree = np.bincount(actual.faces.ravel(), minlength=len(new))
            old_degree = np.bincount(reference.faces.ravel(), minlength=len(ref))
            feasible = new_degree[edges.row] == old_degree[edges.col]
            costs = csr_matrix(
                (1.0 + edges.data[feasible] / tolerance, (edges.row[feasible], edges.col[feasible])),
                shape=edges.shape,
            )
            try:
                indices, matches = min_weight_full_bipartite_matching(costs)
            except ValueError as error:
                raise ValueError("Cannot establish a one-to-one vertex correspondence") from error
            mapping[indices] = matches
            displacement = np.linalg.norm(new - ref[mapping], axis=1)
        if not np.array_equal(oriented_faces(reference.faces), oriented_faces(mapping[actual.faces])):
            raise ValueError("Triangle connectivity or orientation differs")
    if displacement.max() > tolerance:
        raise ValueError(f"Vertex displacement {displacement.max():.7g} exceeds {tolerance:.7g}")
    expected, measured = topology(reference), topology(actual)
    if measured != expected:
        raise ValueError(f"Topology differs: {measured} versus {expected}")
    return dict(
        vertices=len(ref),
        faces=len(reference.faces),
        topology=measured,
        max_vertex_distance=float(displacement.max()),
        tolerance=tolerance,
        tolerance_voxels=0.01,
        resolution=resolution,
        oriented_connectivity_equal=True,
    )


def compare_summary(expected, actual, path="summary"):
    """Compare reaggregated JSON, keeping all identities, counts, and categories exact."""
    if type(expected) is not type(actual):
        raise ValueError(f"Different value types at {path}")
    if isinstance(expected, dict):
        if expected.keys() != actual.keys():
            raise ValueError(f"Different fields at {path}")
        for name in expected:
            compare_summary(expected[name], actual[name], f"{path}.{name}")
    elif isinstance(expected, list):
        if len(expected) != len(actual):
            raise ValueError(f"Different lengths at {path}")
        for index, (old, new) in enumerate(zip(expected, actual, strict=True)):
            compare_summary(old, new, f"{path}[{index}]")
    elif isinstance(expected, float):
        if not isclose(expected, actual, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError(f"Recomputed value at {path} differs: {actual} versus {expected}")
    elif expected != actual:
        raise ValueError(f"Different value at {path}: {actual} versus {expected}")
