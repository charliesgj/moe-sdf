"""Check distance/sign conventions and marching-cubes coordinates on known shapes."""
from pathlib import Path
import tempfile
import io
import json
import unittest
import numpy as np
import torch
import trimesh
from sdf_project.mesh_data import normalized_mesh, signed_distance, sample_surface, check_signs, PreparedMesh
from sdf_project.journal import sha256
from sdf_project.mesh_evaluation import extract_surface
from sdf_project.models import build_model, load_model


class MeshTests(unittest.TestCase):
    def test_checkpoint_reload_preserves_sphere_and_mesh_models(self):
        torch.manual_seed(91)
        x = torch.randn(11, 3)
        base = {"model": "moe", "experts": 4, "width": 8, "depth": 1,
                "radius": .6, "seed": 1, "anchors": "fps", "sigma": .35}
        for kind in ["sphere-moe", "mesh-moe", "baseline"]:
            config = base.copy()
            anchors = None
            if kind == "mesh-moe":
                config["data"] = "nonexistent-path-not-needed-to-restore-model"
                p = torch.randn(4, 3)
                anchors = (p, torch.nn.functional.normalize(p, dim=-1))
            if kind == "baseline":
                config["model"] = "baseline"
            model = build_model(config, anchors)
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.add_(.01 * torch.randn_like(parameter))
            memory = io.BytesIO()
            torch.save({"config": config, "state_dict": model.state_dict()}, memory)
            memory.seek(0)
            restored = load_model(torch.load(memory, weights_only=True))
            torch.testing.assert_close(restored(x), model(x), rtol=0, atol=0)

    def test_training_loader_excludes_test_arrays_and_detects_data_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            arrays = {"train_x": np.zeros((3, 3), dtype=np.float32),
                      "validation_x": np.ones((3, 3), dtype=np.float32),
                      "test_uniform_x": np.full((3, 3), 2, dtype=np.float32)}
            np.savez(directory / "samples.npz", **arrays)
            np.savez(directory / "mesh.npz", vertices=np.zeros((3, 3)), faces=[[0, 1, 2]])
            metadata = {"samples_sha256": sha256(directory / "samples.npz"),
                        "mesh_sha256": sha256(directory / "mesh.npz")}
            (directory / "metadata.json").write_text(json.dumps(metadata))
            training = PreparedMesh(directory, mode="train")
            evaluation = PreparedMesh(directory, mode="evaluation")
            self.assertEqual(set(training.arrays), {"train_x", "validation_x"})
            self.assertEqual(set(evaluation.arrays), {"test_uniform_x"})
            np.savez(directory / "samples.npz", train_x=np.ones((3, 3)))
            with self.assertRaises(ValueError):
                PreparedMesh(directory, mode="train")

    def test_normalization_inverse_and_triangle_distance(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "box.ply"
            box = trimesh.creation.box(extents=[2, 1, 1])
            box.apply_translation([3, -2, 5])
            box.export(path)
            mesh, metadata = normalized_mesh(path)
            scale = metadata["normalization"]["world_to_normalized_scale"]
            center = np.array(metadata["normalization"]["world_center"])
            np.testing.assert_allclose(np.sort((mesh.vertices/scale+center)[:, 0]), np.sort(box.vertices[:, 0]))
            points = np.array([[0, 0, 0], [1, 0, 0], [.8, 0, 0], [0, 0, .9]])
            np.testing.assert_allclose(signed_distance(mesh, points), [-.4, .2, 0, .5], atol=1e-6)
            # The face-interior query is much closer to the triangle than a vertex.
            vertex_distance = np.linalg.norm(mesh.vertices - points[-1], axis=1).min()
            self.assertGreater(vertex_distance, .8)
            self.assertEqual(check_signs(mesh)["outward_positive_fraction"], 1)

    def test_invalid_open_mesh_rejected_and_global_orientation_recorded(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "box.ply"
            box = trimesh.creation.box()
            box.invert()
            box.export(path)
            mesh, metadata = normalized_mesh(path)
            self.assertTrue(metadata["flipped_global_orientation"])
            self.assertGreater(mesh.volume, 0)
            box.update_faces(np.arange(len(box.faces)-1))
            box.export(path)
            with self.assertRaises(ValueError):
                normalized_mesh(path)

    def test_surface_samples_are_reproducible_and_have_unit_normals(self):
        mesh = trimesh.creation.box(extents=[1, 2, 3])
        p, n = sample_surface(mesh, 2000, np.random.default_rng(11))
        p2, n2 = sample_surface(mesh, 2000, np.random.default_rng(11))
        np.testing.assert_array_equal(p, p2)
        np.testing.assert_array_equal(n, n2)
        np.testing.assert_allclose(np.linalg.norm(n, axis=-1), 1)
        np.testing.assert_allclose(np.abs(p / np.array([.5, 1, 1.5])).max(-1), 1, atol=1e-6)
        # Expected fraction on the two largest faces = 6/11.
        self.assertLess(abs(np.mean(abs(n[:, 0]) > .5) - 6/11), .04)

    def test_marching_cubes_uses_world_coordinates_and_outward_orientation(self):
        model = lambda x: x.norm(dim=-1) - .6
        mesh, metrics = extract_surface(model, resolution=40)
        self.assertEqual(metrics["reconstruction_status"], "extracted")
        self.assertEqual(metrics["reconstruction_euler_number"], 2)
        self.assertTrue(mesh.is_watertight)
        self.assertGreater(mesh.volume, 0)
        self.assertLess(np.max(np.abs(np.linalg.norm(mesh.vertices, axis=-1)-.6)), .003)
        self.assertEqual(metrics["negative_grid_boundary_fraction"], 0)


if __name__ == "__main__":
    unittest.main()
