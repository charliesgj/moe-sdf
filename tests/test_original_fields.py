"""Regression checks for the original study's published field metrics."""
import unittest

import numpy as np

from submission.original_fields import field_metrics, require_close


class OriginalFieldMetricsTest(unittest.TestCase):
    def setUp(self):
        self.targets = {"common": np.array([0., 2., 1., 1., 1., -1.]),
                        "uniform": np.array([1., 1.]), "near_0.05": np.array([-1., 1.])}
        self.predictions = {"common": np.array([6., 2., 1., 1., 1., 1.]),
                            "uniform": np.array([2., 3.]), "near_0.05": np.array([-2., 2.])}
        self.group = np.array([0, 2, 3, 3, 3, 3])

    def test_distinct_profiles_and_imbalanced_paired_signs(self):
        values, _ = field_metrics(self.predictions, self.targets, self.group)
        self.assertAlmostEqual(values["primary_mae"], 8 / 6)
        self.assertAlmostEqual(values["fine_near_mae"], 2 / 5)
        self.assertEqual(values["uniform_mae"], 1.5)
        self.assertEqual(values["broad_near_mae"], 1)
        self.assertEqual(values["paired_sign_accuracy"], .5)

    def test_rejects_missing_class_and_broadcast_distances(self):
        self.targets["common"][-1] = 1
        with self.assertRaisesRegex(ValueError, "sign class"):
            field_metrics(self.predictions, self.targets, self.group)
        self.predictions["uniform"] = np.array([[1.], [1.]])
        with self.assertRaisesRegex(ValueError, "per query"):
            field_metrics(self.predictions, self.targets, self.group)

    def test_rejects_changed_reported_value_or_nonfinite_prediction(self):
        require_close("fixture", .004000001, .004, 2e-8, 2e-5)
        for changed in (.0041, np.nan, np.inf):
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "fixture"):
                require_close("fixture", changed, .004, 2e-8, 2e-5)
