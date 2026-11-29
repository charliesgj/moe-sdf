"""Controls for the budget study's experimental design and reported contrasts."""

from pathlib import Path
import sys
import unittest

import numpy as np
import torch

STUDY = Path(__file__).resolve().parents[1] / "runs/expert-budget"
sys.path.insert(0, str(STUDY))
from train import matrix, read
from freeze import check_validation_trace as validate_trace
from evaluate import balanced, split_check
from summarize import summarize
from report_tables import sync
from sdf_project.mesh_data import PreparedMesh


class BudgetStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = read(STUDY / "plan.json")
        cls.rows = []
        for obj, seed, sampler, k in matrix(cls.plan):
            distance = 1 + list(cls.plan["objects"]).index(obj) + seed
            error = distance * (0.75 if sampler == "fps" else 1)
            cls.rows.append(
                dict(
                    object=obj,
                    seed=seed,
                    sampler=sampler,
                    k=k,
                    common_mae=error,
                    broad_mae=2 * error,
                    offset_sign=0.75,
                    coverage_p95=1 / k if k else None,
                    query_ms=1,
                    seconds=10,
                    selected_step=12000 if seed == 0 else 5000,
                    parameters=100 + k,
                    topology_match=seed == 0,
                )
            )

    def test_complete_paired_design(self):
        arms = list(matrix(self.plan))
        self.assertEqual(len(set(arms)), 63)
        self.assertEqual(sum(a[2] == "mlp" for a in arms), 9)
        self.assertEqual(
            len(
                {
                    seed
                    for seeds in self.plan["evaluation"]["seeds_by_object"].values()
                    for seed in seeds
                }
            ),
            9,
        )

    def test_identical_training_candidates_and_nested_anchors(self):
        for obj in self.plan["objects"].values():
            data = PreparedMesh(
                STUDY.parents[1] / obj["data"], expected_hash=obj["samples_sha256"], mode="train"
            )
            for seed in self.plan["seeds"]:
                for sampler in self.plan["samplers"]:
                    largest = data.anchor_indices(32, seed + 100, sampler)
                    for k in (8, 16):
                        self.assertTrue(
                            torch.equal(largest[:k], data.anchor_indices(k, seed + 100, sampler))
                        )

    def test_missing_and_duplicate_do_not_yield_headline(self):
        for rows in (self.rows[:-1], self.rows[:-1] + [self.rows[0]], self.rows + [self.rows[0]]):
            with self.assertRaisesRegex(ValueError, "study cells"):
                summarize(self.plan, rows)

    def test_equal_object_means_and_paired_direction(self):
        result = summarize(self.plan, list(reversed(self.rows)))
        self.assertEqual(result["arms"]["MLP"]["macro"]["common_mae"], 3)
        self.assertEqual(result["arms"]["MLP"]["by_object"]["40311"]["common_seed_sd"], 1)
        self.assertEqual(result["arms"]["MLP"]["common_object_sd"], 1)
        self.assertEqual(result["arms"]["MLP"]["topology_matches"], 3)
        self.assertEqual(result["validation_selection"]["at_final_validation"], 21)
        for pair in result["fps_vs_random"].values():
            self.assertEqual(set(pair["leave_one_object_out_common_change_pct"].values()), {-25.0})

            self.assertEqual(pair["fps_change_pct"]["common_mae"], -25)
            self.assertEqual(pair["fps_lower"]["common_mae"], 9)
            self.assertEqual(pair["fps_lower"]["coverage_p95"], 0)

    def test_split_overlap_all_pairs(self):
        splits = [np.full((1, 3), i, dtype="f") for i in range(4)]
        split_check(*splits)
        for i in range(3):
            for j in range(i + 1, 4):
                repeated = splits.copy()
                repeated[j] = repeated[i].copy()
                with self.assertRaises(ValueError):
                    split_check(*repeated)

    def test_offset_sign_balances_classes_and_excludes_zero_labels(self):
        pred, truth = np.array([-1, 1, 1, 1, 0]), np.array([-1, -1, 1, 1, 0])
        self.assertEqual(balanced(pred, truth), 0.75)
        for bad_pred, bad_truth in ((pred, np.ones(5)), (pred[:, None], truth), (pred * np.nan, truth)):
            with self.assertRaises(ValueError):
                balanced(bad_pred, bad_truth)

    def test_selection_uses_earliest_validation_minimum(self):
        row = {**self.rows[0], "selected_step": 200, "validation_mse": 1.0}
        scores = [[100, 2.0], [200, 1.0], [300, 1.0]]
        validate_trace(scores, row, 300)
        for bad_trace, bad_row in ((scores[1:], row), (scores, {**row, "selected_step": 300})):
            with self.assertRaises(ValueError):
                validate_trace(bad_trace, bad_row, 300)

    def test_published_tables_flag_stale_or_missing_entries(self):
        summary = summarize(self.plan, self.rows)
        old = "\n".join(
            f"<!-- budget-{n}-start -->\nstale\n<!-- budget-{n}-end -->" for n in ("arms", "effects")
        )
        new = sync(old, summary)
        self.assertNotIn("stale", new)
        self.assertEqual(sync(new, summary), new)
        self.assertIn("-25.00%", new)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            sync(old + "\n" + old, summary)

    def test_coordinate_overlap_recognizes_signed_zero_and_rejects_nan(self):
        z = np.zeros((1, 3), dtype="f")
        with self.assertRaisesRegex(ValueError, "overlap"):
            split_check(z, z + 1, z + 2, -z)
        with self.assertRaisesRegex(ValueError, "finite"):
            split_check(z, z + 1, z + 2, z * np.nan)

    def test_validation_check_rejects_nonfinite_loss_even_after_valid_minimum(self):
        row = {**self.rows[0], "selected_step": 100, "validation_mse": 1.0}
        with self.assertRaisesRegex(ValueError, "Invalid validation MSE"):
            validate_trace([[100, 1.0], [200, float("nan")]], row, 200)
