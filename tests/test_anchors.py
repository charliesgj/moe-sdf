"""Normal-aware FPS properties, held-out coverage, and legacy sampler behavior."""
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from sdf_project.anchor_metrics import anchor_coverage
from sdf_project.geometry import farthest_point_indices, geometry_aware_farthest_point_indices, make_anchors
from sdf_project.journal import sha256
from sdf_project.mesh_data import PreparedMesh


class AnchorTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(10)
        self.points = torch.randn(40, 3, generator=generator, dtype=torch.float64)
        self.normals = torch.randn(40, 3, generator=generator, dtype=torch.float64)

    def test_zero_weight_recovers_spatial_fps_exactly(self):
        expected = farthest_point_indices(self.points, 9)
        actual = geometry_aware_farthest_point_indices(self.points, self.normals, 9, 0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_normal_diversity_changes_a_declared_toy_selection(self):
        points = torch.tensor([[0., 0, 0], [1., 0, 0], [.1, 0, 0], [.4, 0, 0]])
        normals = torch.tensor([[0., 0, 1], [0., 0, 1], [0., 0, -1], [0., 0, 1]])
        self.assertEqual(farthest_point_indices(points, 2).tolist(), [0, 1])
        self.assertEqual(geometry_aware_farthest_point_indices(points, normals, 2, 1.).tolist(), [0, 2])

    def test_rotation_translation_and_uniform_scale_invariance(self):
        expected = geometry_aware_farthest_point_indices(self.points, self.normals, 9, .2)
        rotation = torch.tensor([[0., -1, 0], [1., 0, 0], [0., 0, 1]], dtype=torch.float64)
        rotated = geometry_aware_farthest_point_indices(self.points @ rotation.T + 3,
                                                        self.normals @ rotation.T, 9, .2)
        scaled = geometry_aware_farthest_point_indices(3*self.points, 7*self.normals, 9, .6)
        torch.testing.assert_close(expected, rotated, rtol=0, atol=0)
        torch.testing.assert_close(expected, scaled, rtol=0, atol=0)

    def test_duplicate_features_keep_distinct_deterministic_indices(self):
        points = torch.zeros(8, 3)
        normals = torch.ones_like(points)
        selected = geometry_aware_farthest_point_indices(points, normals, 8)
        self.assertEqual(selected.tolist(), list(range(8)))
        torch.testing.assert_close(selected, geometry_aware_farthest_point_indices(points, normals, 8))

    def test_coverage_matches_known_distances_and_oriented_normals(self):
        points = torch.tensor([[.5, 0, 0], [1.5, 0, 0]], dtype=torch.float64)
        anchors = torch.tensor([[0., 0, 0], [2., 0, 0]], dtype=torch.float64)
        normals = torch.tensor([[0., 0, 1], [0., 0, 1]], dtype=torch.float64)
        anchor_normals = torch.tensor([[0., 0, 1], [0., 0, -1]], dtype=torch.float64)
        metric = anchor_coverage(points, normals, anchors, anchor_normals, .5)
        self.assertAlmostEqual(metric["euclidean_mean"], .5)
        self.assertAlmostEqual(metric["euclidean_max"], .5)
        self.assertAlmostEqual(metric["joint_mean"], (.5 + math.sqrt(1.25))/2)
        self.assertAlmostEqual(metric["nearest_spatial_normal_angle_degrees_mean"], 90.)

    def test_adding_anchors_cannot_worsen_spatial_or_joint_coverage(self):
        small = anchor_coverage(self.points, self.normals, self.points[:2], self.normals[:2])
        large = anchor_coverage(self.points, self.normals, self.points[:8], self.normals[:8])
        for prefix in ("euclidean", "joint"):
            for statistic in ("mean", "p95", "max"):
                self.assertLessEqual(large[f"{prefix}_{statistic}"], small[f"{prefix}_{statistic}"] + 1e-12)

    def test_training_candidate_pool_preserves_legacy_random_and_fps(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            np.savez(directory/"samples.npz", train_p=self.points.numpy().astype(np.float32),
                     train_n=self.normals.numpy().astype(np.float32), test_p=np.zeros((100, 3), dtype=np.float32))
            np.savez(directory/"mesh.npz", vertices=np.zeros((3, 3)), faces=[[0, 1, 2]])
            metadata = {"samples_sha256": sha256(directory/"samples.npz"), "mesh_sha256": sha256(directory/"mesh.npz")}
            (directory/"metadata.json").write_text(json.dumps(metadata))
            data = PreparedMesh(directory, mode="train")
            self.assertNotIn("test_p", data.arrays)
            for method in ("random", "fps", "geometry-fps"):
                generator = torch.Generator().manual_seed(100)
                candidate_ids = torch.randperm(40, generator=generator)[:24]
                if method == "random":
                    expected = candidate_ids[torch.randperm(24, generator=generator)[:8]]
                elif method == "fps":
                    expected = candidate_ids[farthest_point_indices(data.tensor("train_p")[candidate_ids], 8)]
                else:
                    expected = candidate_ids[geometry_aware_farthest_point_indices(
                        data.tensor("train_p")[candidate_ids], data.tensor("train_n")[candidate_ids], 8, .2)]
                rng_before = torch.random.get_rng_state().clone()
                actual = data.anchor_indices(8, 100, method, candidates=24)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(torch.random.get_rng_state(), rng_before, rtol=0, atol=0)
                self.assertEqual(len(set(actual.tolist())), 8)
                self.assertTrue(set(actual.tolist()).issubset(set(candidate_ids.tolist())))
                points, normals = data.anchors(8, 100, method, candidates=24)
                torch.testing.assert_close(points, data.tensor("train_p")[actual], rtol=0, atol=0)
                torch.testing.assert_close(normals, data.tensor("train_n")[actual], rtol=0, atol=0)

    def test_geometry_strategy_is_available_for_sphere_anchors(self):
        standard = make_anchors(8, .6, 5, "fps")
        spatial = make_anchors(8, .6, 5, "geometry-fps", normal_weight=0)
        for actual, expected in zip(spatial, standard):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        points, normals = make_anchors(8, .6, 5, "geometry-fps")
        torch.testing.assert_close(points.norm(dim=-1), torch.full((8,), .6))
        torch.testing.assert_close(normals.norm(dim=-1), torch.ones(8))

    def test_invalid_geometry_and_coverage_inputs_are_rejected(self):
        for weight in (-1., float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                geometry_aware_farthest_point_indices(self.points, self.normals, 4, weight)
            with self.assertRaises(ValueError):
                anchor_coverage(self.points, self.normals, self.points[:4], self.normals[:4], weight)
        with self.assertRaises(ValueError):
            geometry_aware_farthest_point_indices(self.points, torch.zeros_like(self.normals), 4)
        with self.assertRaises(ValueError):
            geometry_aware_farthest_point_indices(self.points, self.normals[:3], 4)
        with self.assertRaises(ValueError):
            geometry_aware_farthest_point_indices(self.points, self.normals, 41)
        with self.assertRaises(ValueError):
            anchor_coverage(self.points[:0], self.normals[:0], self.points[:4], self.normals[:4])


if __name__ == "__main__":
    unittest.main()
