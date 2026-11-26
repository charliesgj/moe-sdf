from pathlib import Path
import runpy
import tempfile
import unittest

from sdf_project.mesh_data import check_signs, normalized_mesh

geometry_obj = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                  "runs/shapenet-extension/geometry_obj.py"))["geometry_obj"]
POSITIONS = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n"
FACES = [(1, 3, 2), (1, 2, 4), (1, 4, 3), (2, 3, 4)]


def obj_text(faces):
    return POSITIONS + "".join("f %d %d %d\n" % f for f in faces)


class ShapeNetGeometryTests(unittest.TestCase):
    def test_reverse_rendering_faces_recover_the_original_tetrahedron(self):
        with tempfile.TemporaryDirectory() as folder:
            original, derived = (Path(folder) / s for s in ("original.obj", "geometry.obj"))
            original.write_text(obj_text(FACES + [f[::-1] for f in FACES]))
            stats = geometry_obj(original, derived)
            self.assertEqual(stats["opposite_winding_pairs"], 4)
            self.assertEqual(derived.read_text(), obj_text(FACES))
            mesh, _ = normalized_mesh(derived)
            self.assertEqual(mesh.euler_number, 2)
            self.assertEqual(check_signs(mesh)["inward_negative_fraction"], 1.0)

    def test_open_source_stays_open_and_same_wound_duplicates_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            original, derived = (Path(folder) / s for s in ("original.obj", "geometry.obj"))
            open_faces = FACES[:-1]
            original.write_text(obj_text(open_faces + [f[::-1] for f in open_faces]))
            geometry_obj(original, derived)
            with self.assertRaisesRegex(ValueError, "watertight"):
                normalized_mesh(derived)
            original.write_text(obj_text(FACES + [FACES[0]]))
            with self.assertRaisesRegex(ValueError, "opposite-winding"):
                geometry_obj(original, derived)
