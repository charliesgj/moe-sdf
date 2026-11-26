"""Statistical denominators, missing-data policy, and frozen runner commands."""
from copy import deepcopy
import math
from pathlib import Path
import unittest

from sdf_project.run_study import training_command, evaluation_command, validate_plan
from sdf_project.study import METRICS, build_summary, sample_statistics


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.objects = [{"object_id": "a", "euler_number": 2}, {"object_id": "b", "euler_number": 2}]
        self.rows = []
        for index, item in enumerate(self.objects):
            for seed in [0, 1, 2]:
                value = 1+2*index+seed
                metrics = {name: value for name in METRICS}
                metrics.update(reconstruction_watertight=True, reconstruction_components=1, reconstruction_euler_number=2)
                self.rows.append({"object_id": item["object_id"], "family": "distance", "seed": seed,
                                  "status": "complete", "metrics": metrics})

    def summary(self, rows=None):
        return build_summary(self.rows if rows is None else rows, self.objects, [0, 1, 2], ["distance"])

    def test_sample_sd_uses_n_minus_one_and_singletons_are_explicit(self):
        result = sample_statistics([1., 2., 3.], 3)
        self.assertEqual(result["mean"], 2.)
        self.assertEqual(result["seed_sd"], 1.)
        self.assertTrue(result["complete"])
        self.assertIsNone(sample_statistics([1.], 1)["seed_sd"])
        self.assertIsNone(sample_statistics([], 3)["mean"])

    def test_equal_object_macro_keeps_seed_and_object_spread_separate(self):
        result = self.summary()
        self.assertEqual(result["completed"], 6)
        metric = result["macro"]["distance"]["metrics"]["near_sdf_mae"]
        self.assertEqual(metric["mean"], 3.)
        self.assertAlmostEqual(metric["between_object_sd"], math.sqrt(2))
        self.assertEqual(metric["mean_seed_sd"], 1.)
        self.assertEqual(result["macro"]["distance"]["topology_matched"], 6)

    def test_missing_cell_withholds_headline_macro(self):
        result = self.summary(self.rows[:-1])
        self.assertEqual(result["pending"], 1)
        self.assertIsNone(result["macro"]["distance"]["metrics"]["near_sdf_mae"]["mean"])
        self.assertFalse(result["macro"]["distance"]["metrics"]["near_sdf_mae"]["complete"])
        self.assertEqual(result["by_object"]["b"]["distance"]["metrics"]["near_sdf_mae"]["n"], 2)

    def test_execution_failure_stays_in_planned_denominator(self):
        rows = deepcopy(self.rows)
        rows[-1]["status"] = "failed"
        rows[-1]["metrics"] = {}
        result = self.summary(rows)
        self.assertEqual((result["planned"], result["completed"], result["failed"], result["pending"]), (6, 5, 1, 0))
        self.assertEqual(result["macro"]["distance"]["planned"], 6)
        self.assertEqual(result["macro"]["distance"]["topology_matched"], 5)
        self.assertIsNone(result["macro"]["distance"]["metrics"]["near_sdf_mae"]["mean"])

    def test_geometry_failure_is_retained_without_selective_chamfer_averaging(self):
        rows = deepcopy(self.rows)
        rows[-1]["metrics"]["reconstruction_watertight"] = False
        rows[-1]["metrics"]["sampled_surface_chamfer_l1_mean"] = None
        result = self.summary(rows)
        self.assertEqual(result["completed"], 6)
        self.assertEqual(result["macro"]["distance"]["topology_matched"], 5)
        self.assertIsNone(result["macro"]["distance"]["metrics"]["sampled_surface_chamfer_l1_mean"]["mean"])
        self.assertEqual(result["macro"]["distance"]["metrics"]["near_sdf_mae"]["mean"], 3.)

    def test_duplicate_unknown_and_nonfinite_cells_are_rejected(self):
        with self.assertRaises(ValueError):
            self.summary(self.rows + [self.rows[0]])
        rows = deepcopy(self.rows)
        rows[0]["seed"] = 99
        with self.assertRaises(ValueError):
            self.summary(rows)
        rows = deepcopy(self.rows)
        rows[0]["metrics"]["near_sdf_mae"] = float("nan")
        with self.assertRaises(ValueError):
            self.summary(rows)
        with self.assertRaises(ValueError):
            sample_statistics([float("inf")], 1)

    def plan(self):
        return {"objects": [{"object_id": "a", "euler_number": 2, "data": "prepared mesh/a", "samples_sha256": "hash"}],
                "models": [{"name": "kernel", "model": "kernel", "width": 120, "depth": 2}],
                "seeds": [0, 1, 2], "steps": 4000, "threads": 1, "device": "cpu", "experts": 16,
                "anchors": "fps", "batch_size": 256, "grad_batch_size": 64, "lr": .001,
                "validation_every": 100, "evaluation_samples": 4096, "grid_resolution": 64,
                "loss_weights": {"sdf": 1., "eikonal": .05, "surface": .1, "normal": .01},
                "query_width": 32, "attention_dim": 16, "attention_temperature": 4.,
                "initial_sigma": .35, "kernel_features": 16, "residual_features": 32, "feature_floor": .0001}

    def test_commands_preserve_plan_budget_arguments_and_space_paths(self):
        plan = self.plan()
        validate_plan(plan)
        command = training_command(plan, plan["objects"][0], plan["models"][0], 2, Path("runs/study/a/kernel-s2"))
        self.assertEqual(command[command.index("--data")+1], "prepared mesh/a")
        self.assertEqual(command[command.index("--steps")+1], "4000")
        self.assertEqual(command[command.index("--seed")+1], "2")
        self.assertEqual(command[command.index("--width")+1], "120")
        evaluation = evaluation_command(plan, Path("runs/study/a/kernel-s2"))
        self.assertEqual(evaluation[evaluation.index("--samples")+1], "4096")
        self.assertEqual(evaluation[evaluation.index("--kernel-inference")+1], "cached")

    def test_content_attention_command_uses_explicit_mode(self):
        plan = self.plan()
        model = {"name": "content", "model": "attention", "attention_mode": "content", "width": 32, "depth": 2}
        command = training_command(plan, plan["objects"][0], model, 0, Path("run"))
        self.assertEqual(command[command.index("--attention-mode")+1], "content")

    def test_plan_rejects_duplicate_seeds_unsafe_ids_and_unsupported_losses(self):
        for change in ("seed", "name", "loss"):
            plan = self.plan()
            if change == "seed":
                plan["seeds"] = [0, 0]
            elif change == "name":
                plan["objects"][0]["object_id"] = "../other"
            else:
                plan["loss_weights"]["sdf"] = 2.
            with self.assertRaises(ValueError):
                validate_plan(plan)


if __name__ == "__main__":
    unittest.main()
