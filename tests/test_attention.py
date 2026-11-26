"""Learned gates: mathematical limits, full derivatives, and saved-model behavior."""
import io
import math
import unittest

import torch

from sdf_project.diagnostics import gate_statistics
from sdf_project.geometry import make_anchors
from sdf_project.models import AttentionMoE, DistanceMoE, build_model, load_model, spatial_gradient


class AttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(21)
        self.points, self.normals = make_anchors(4, .6, 13)

    def model(self, mode="learned"):
        return AttentionMoE(self.points, self.normals, width=8, depth=1,
                            query_width=9, attention_dim=7, attention_mode=mode).double()

    def test_logits_are_content_times_gaussian_after_normalization(self):
        x = torch.tensor([[.15, -.22, .41], [-.1, .3, .2]], dtype=torch.float64)
        for mode in ["content", "fixed", "learned"]:
            with self.subTest(mode=mode):
                model = self.model(mode)
                similarity = model.query_net(x) @ model.keys.weight.T / math.sqrt(7)
                unnormalized = similarity.exp()
                if mode != "content":
                    distance2 = (x[:, None] - model.points).square().sum(-1)
                    unnormalized = unnormalized * (-distance2 / (2*model.effective_sigma().square())).exp()
                expected = unnormalized / unnormalized.sum(-1, keepdim=True)
                torch.testing.assert_close(model.gates(x), expected, rtol=1e-7, atol=1e-9)

    def test_zero_content_recovers_gaussian_and_uniform_limits(self):
        x = torch.randn(8, 3, dtype=torch.float64)
        baseline = DistanceMoE(self.points, self.normals, width=8, depth=1).double()
        for mode in ["content", "fixed", "learned"]:
            model = self.model(mode)
            with torch.no_grad():
                model.query_net[-1].weight.zero_()
                model.query_net[-1].bias.zero_()
            expected = (torch.full((8, 4), .25, dtype=x.dtype) if mode == "content"
                        else baseline.gates(x))
            torch.testing.assert_close(model.gates(x), expected, rtol=2e-7, atol=2e-8)

    def test_full_spatial_derivative_and_parameter_gradients(self):
        for mode in ["content", "fixed", "learned"]:
            with self.subTest(mode=mode):
                model = self.model(mode)
                x = torch.tensor([[.23, -.11, .48]], dtype=torch.float64, requires_grad=True)
                gradient = spatial_gradient(model(x), x)
                finite = torch.empty_like(x)
                h = 1e-6
                with torch.no_grad():
                    for index in range(3):
                        delta = torch.zeros_like(x)
                        delta[0, index] = h
                        finite[0, index] = (model(x+delta)-model(x-delta)).item()/(2*h)
                torch.testing.assert_close(gradient, finite, rtol=1e-6, atol=1e-8)
                # A frozen gate would incorrectly retain only the normal mixture.
                frozen = model.gates(x).detach() @ model.normals
                self.assertGreater((gradient-frozen).abs().max().item(), 1e-4)
                fresh = x.detach().requires_grad_(True)
                prediction = model(fresh)
                derivative = spatial_gradient(prediction, fresh, create_graph=True)
                loss = prediction.square().mean() + (derivative.norm(dim=-1)-1).square().mean()
                loss.backward()
                for parameter in [model.query_net[0].weight, model.query_net[-1].weight,
                                  model.keys.weight] + ([model.raw_sigma] if mode == "learned" else []):
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all())
                    self.assertGreater(parameter.grad.abs().max().item(), 1e-12)

    def test_second_derivatives_are_defined_at_an_anchor(self):
        model = self.model()
        # gradcheck perturbs inputs in place; do not alias the fixed anchor buffer.
        x = model.points[:1].detach().clone().requires_grad_(True)
        self.assertTrue(torch.autograd.gradcheck(model, (x,), eps=1e-6, atol=1e-6, rtol=1e-4))
        self.assertTrue(torch.autograd.gradgradcheck(model, (x,), eps=1e-6, atol=1e-6, rtol=1e-4))

    def test_positive_scale_and_finite_extreme_softmax(self):
        model = self.model()
        self.assertAlmostEqual(model.effective_sigma().item(), .35, places=6)
        with torch.no_grad():
            model.raw_sigma.fill_(-1000)
        self.assertGreaterEqual(model.effective_sigma().item(), model.sigma_floor)
        x = torch.tensor([[20., -20., 10.]], dtype=torch.float64)
        weights = model.gates(x)
        self.assertTrue(torch.isfinite(weights).all())
        self.assertTrue((weights >= 0).all())
        torch.testing.assert_close(weights.sum(-1), torch.ones(1, dtype=x.dtype))
        with torch.no_grad():
            model.raw_sigma.fill_(1000)
        self.assertTrue(torch.isfinite(model.effective_sigma()))

    def test_distance_modulation_penalizes_farther_anchors(self):
        points = torch.tensor([[.1, 0, 0], [.5, 0, 0], [.9, 0, 0]])
        model = AttentionMoE(points, torch.ones_like(points), width=4, depth=1)
        with torch.no_grad():
            model.query_net[-1].weight.zero_()
            model.query_net[-1].bias.zero_()
        logits = model.gate_logits(torch.zeros(1, 3))[0]
        self.assertTrue(logits[0] > logits[1] > logits[2])

    def test_modes_start_with_identical_experts_queries_and_keys(self):
        states = []
        for mode in ["content", "fixed", "learned"]:
            torch.manual_seed(123)
            states.append(self.model(mode).state_dict())
        for key in states[0]:
            torch.testing.assert_close(states[0][key], states[1][key], rtol=0, atol=0)
            torch.testing.assert_close(states[0][key], states[2][key], rtol=0, atol=0)
        torch.manual_seed(123)
        distance = DistanceMoE(self.points, self.normals, width=8, depth=1).double()
        for key, value in distance.state_dict().items():
            torch.testing.assert_close(states[0][key], value, rtol=0, atol=0)

    def test_checkpoint_roundtrip_needs_no_mesh_directory(self):
        x = torch.randn(11, 3)
        for mode in ["content", "fixed", "learned"]:
            config = {"model": "attention", "data": "does-not-exist", "width": 8,
                      "depth": 1, "sigma": .35, "attention_dim": 7, "query_width": 9,
                      "attention_mode": mode, "attention_temperature": 2.0}
            model = build_model(config, anchors=(self.points, self.normals))
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.add_(.01 * torch.randn_like(parameter))
            memory = io.BytesIO()
            torch.save({"config": config, "state_dict": model.state_dict()}, memory)
            memory.seek(0)
            restored = load_model(torch.load(memory, weights_only=True))
            torch.testing.assert_close(restored(x), model(x), rtol=0, atol=0)
            torch.testing.assert_close(restored.gates(x), model.gates(x), rtol=0, atol=0)

    def test_gate_diagnostics_detect_uniform_and_concentrated_usage(self):
        model = self.model("content")
        x = torch.randn(15, 3, dtype=torch.float64)
        with torch.no_grad():
            model.query_net[-1].weight.zero_()
            model.query_net[-1].bias.zero_()
        uniform = gate_statistics(model, x)
        self.assertAlmostEqual(uniform["mean_entropy_nats"], math.log(4), places=12)
        self.assertAlmostEqual(uniform["effective_experts_per_query"], 4, places=12)
        self.assertAlmostEqual(sum(uniform["marginal_mass"]), 1, places=12)
        self.assertEqual(uniform["low_usage_experts"], 0)
        with torch.no_grad():
            model.query_net[-1].bias.fill_(1)
            model.keys.weight.zero_()
            model.keys.weight[0].fill_(1000)
        concentrated = gate_statistics(model, x)
        self.assertAlmostEqual(concentrated["effective_experts_per_query"], 1, places=12)
        self.assertEqual(concentrated["low_usage_experts"], 3)

    def test_invalid_gate_parameters_are_rejected(self):
        for kwargs in [{"attention_mode": "unknown"}, {"attention_dim": 0}, {"query_width": 0},
                       {"temperature": 0}, {"temperature": float("nan")},
                       {"sigma": 1e-5}, {"sigma": float("inf")}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                AttentionMoE(self.points, self.normals, **kwargs)


if __name__ == "__main__":
    unittest.main()
