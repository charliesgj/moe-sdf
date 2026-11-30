"""Controls for geometric equivalence and failure reporting."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np
import trimesh
from submission.portable import compare_mesh, compare_summary
from submission.verify import main


class PortableTests(unittest.TestCase):
    def setUp(self):
        self.mesh = trimesh.creation.icosphere(subdivisions=1)

    def test_tiny_displacement_and_permutation(self):
        mesh = self.mesh
        vertices = mesh.vertices[::-1].copy() + [3e-5, 0, 0]
        faces = len(vertices) - 1 - np.roll(mesh.faces[::-1], 1, axis=1)
        replay = trimesh.Trimesh(vertices, faces, process=False)
        self.assertLess(compare_mesh(mesh, replay)["max_vertex_distance"], 4e-5)

    def test_exact_mesh_and_rotated_face_indices(self):
        self.assertEqual(compare_mesh(self.mesh, self.mesh)["max_vertex_distance"], 0)
        permuted = trimesh.Trimesh(
            self.mesh.vertices, np.roll(self.mesh.faces[::-1], 2, axis=1), process=False
        )
        self.assertTrue(compare_mesh(self.mesh, permuted)["oriented_connectivity_equal"])

    def test_equal_face_count_with_changed_connectivity(self):
        faces = self.mesh.faces.copy()
        faces[0] = faces[1]
        with self.assertRaisesRegex(ValueError, "connectivity"):
            compare_mesh(self.mesh, trimesh.Trimesh(self.mesh.vertices, faces, process=False))

    def test_reject_excessive_displacement(self):
        replay = self.mesh.copy()
        replay.apply_translation([0.001, 0, 0])
        with self.assertRaises(ValueError):
            compare_mesh(self.mesh, replay)

    def test_reject_reversed_faces(self):
        replay = self.mesh.copy()
        replay.invert()
        with self.assertRaises(ValueError):
            compare_mesh(self.mesh, replay)

    def test_reject_missing_triangle(self):
        with self.assertRaises(ValueError):
            compare_mesh(
                self.mesh, trimesh.Trimesh(self.mesh.vertices, self.mesh.faces[:-1], process=False)
            )

    def test_failed_receipt_replaces_stale_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            receipt = folder / "receipt.json"
            receipt.write_text('{"status": "passed"}')
            archive = folder / "damaged.zip"
            with ZipFile(archive, "w") as z:
                z.writestr("moe-sdf/item", "changed")
                z.writestr("moe-sdf/MANIFEST.sha256.json", json.dumps({"moe-sdf/item": "0" * 64}))
            with redirect_stdout(io.StringIO()), self.assertRaisesRegex(AssertionError, "checksum"):
                main(archive, receipt)
            self.assertEqual(json.loads(receipt.read_text())["status"], "failed")

    def test_package_identity_survives_local_timestamp_and_path_changes(self):
        from submission.package import write_archive
        import os

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for i in (0, 1):
                payload = folder / f"input-{i}"
                payload.write_bytes(b"immutable checkpoint bytes")
                os.utime(payload, (1_000_000_000 + i * 300, 1_000_000_000 + i * 300))
                write_archive({"weights/file": payload}, folder / f"{i}.zip")
            self.assertEqual((folder / "0.zip").read_bytes(), (folder / "1.zip").read_bytes())

    def test_missing_new_format_manifest_fails_at_integrity_stage(self):
        with tempfile.TemporaryDirectory() as directory:
            archive, receipt = Path(directory) / "missing.zip", Path(directory) / "receipt.json"
            with ZipFile(archive, "w") as z:
                z.writestr("moe-sdf/submission/verify.py", "")
            with redirect_stdout(io.StringIO()), self.assertRaisesRegex(
                ValueError, "missing its integrity manifest"
            ):
                main(archive, receipt)
            self.assertEqual(json.loads(receipt.read_text())["stage"], "archive and manifest")

    def test_reaggregated_float_tolerance_preserves_counts_and_ranks(self):
        ref = {"mean": [0.0025], "wins": 4, "id": "cohort"}
        compare_summary(ref, {**ref, "mean": [0.0025 + 1e-14]})
        for changed in ({"mean": [0.003]}, {"wins": 5}, {"wins": 4.0}, {"id": "other"}):
            with self.assertRaises(ValueError):
                compare_summary(ref, {**ref, **changed})

    def test_optimized_environment_cannot_silently_disable_checks(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"PYTHONOPTIMIZE": "1"}
        ):
            target = Path(directory) / "receipt.json"
            with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "assertions"):
                main(Path(directory) / "unused.zip", target)
            self.assertEqual(json.loads(target.read_text())["status"], "failed")

    def test_interruption_records_last_stage_and_clears_stale_pass(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.json"
            path.write_text('{"status":"passed"}')

            def interrupt(archive, receipt, save_progress):
                self.assertEqual(json.loads(path.read_text())["status"], "running")
                receipt["stage"] = "test field replay"
                save_progress()
                raise KeyboardInterrupt

            with patch("submission.verify.verify_archive", interrupt), redirect_stdout(
                io.StringIO()
            ), self.assertRaises(KeyboardInterrupt):
                main(Path(directory) / "example.zip", path)
            receipt = json.loads(path.read_text())
            self.assertEqual(
                (receipt["status"], receipt["stage"]), ("interrupted", "test field replay")
            )

    def test_object_sensitivity_uses_shape_means_and_requires_complete_pairs(self):
        from submission.cohort_sensitivity import summarize

        objects = {i: {"dataset": "toy", "category": i} for i in ("a", "b", "c")}
        rows = [
            dict(model_id=i, method=m, seed=seed, mae=value, broad_mae=value)
            for i, factor in zip(objects, (0.5, 1.0, 1.5), strict=True)
            for m in ("mlp", "learned")
            for seed in (0, 1, 2)
            for value in [2 if m == "mlp" else 2 * factor]
        ]
        profile = summarize(objects, rows)["datasets"]["toy"]["profiles"]["mae"]
        self.assertEqual(profile["change_pct"], 0)
        self.assertEqual(profile["drop_one_range_pct"], [-25, 25])
        with self.assertRaisesRegex(ValueError, "single matched"):
            summarize(objects, rows[:-1])

    def test_reordered_close_vertices_can_share_the_same_nearest_neighbor(self):
        vertices = self.mesh.vertices.copy()
        vertices[:2] = [[0.20, 0, 0], [0.20024, 0, 0]]
        reference = trimesh.Trimesh(vertices, self.mesh.faces, process=False)
        moved = vertices.copy()
        moved[:2, 0] = [0.20008, 0.20010]
        replay = trimesh.Trimesh(moved[::-1], len(moved) - 1 - self.mesh.faces[::-1], process=False)
        self.assertAlmostEqual(compare_mesh(reference, replay)["max_vertex_distance"], 0.00014)

    def test_pdf_build_receipt_rejects_stale_figure_or_document(self):
        from submission.render_report import build_inputs, check_build

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            src = root / "submission/sources"
            src.mkdir(parents=True)
            (root / "SUBMISSION_REPORT.md").write_text("![Chart](figure.png)")
            (root / "figure.png").write_bytes(b"first figure")
            for path in (
                src / "template.tex",
                src / "report.tex",
                root / "submission/render_report.py",
            ):
                path.write_text("source")
            pdf = root / "test.pdf"
            pdf.write_bytes(b"pdf output fixture")
            (src / "report-build.json").write_text(json.dumps(build_inputs(root, pdf)))
            check_build(pdf, root)
            (root / "figure.png").write_bytes(b"revised figure")
            with self.assertRaisesRegex(ValueError, "after compilation"):
                check_build(pdf, root)
