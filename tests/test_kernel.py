"""Full finite-kernel output/derivative identities and independent frozen fields."""
import io
import unittest

import torch

from sdf_project.geometry import make_anchors
from sdf_project.kernel_model import KernelMoE, FrozenKernelField
from sdf_project.linear_attention import precompute, cached_planes
from sdf_project.models import load_model, spatial_gradient


class KernelTests(unittest.TestCase):
    def model(self, count=7):
        torch.manual_seed(83)
        points, normals = make_anchors(count, .6, 9)
        model = KernelMoE(points, normals, width=9, depth=2, kernel_features=5,
                          residual_features=7, query_width=8).double()
        with torch.no_grad():
            model.coefficients.normal_(std=.2)
        return model

    def test_dense_regrouped_and_frozen_outputs_match(self):
        for dtype in (torch.float32, torch.float64):
            model = self.model().to(dtype=dtype)
            x = torch.randn(13, 3, dtype=dtype)
            expected = model.forward_dense(x)
            tolerance = 2e-6 if dtype == torch.float32 else 1e-12
            torch.testing.assert_close(model(x), expected, atol=tolerance, rtol=tolerance)
            torch.testing.assert_close(model.freeze()(x), expected, atol=tolerance, rtol=tolerance)

    def test_input_and_all_parameter_gradients_match_including_eikonal(self):
        model = self.model()
        x = torch.randn(11, 3, dtype=torch.float64, requires_grad=True)
        derivatives = []
        parameter_gradients = []
        for forward in (model.forward_dense, model.forward_cached):
            value = forward(x)
            derivative = spatial_gradient(value, x, create_graph=True)
            loss = value.square().mean() + .1*(derivative.norm(dim=-1)-1).square().mean()
            parameter_gradients.append(torch.autograd.grad(loss, tuple(model.parameters())))
            derivatives.append(derivative.detach())
        torch.testing.assert_close(derivatives[0], derivatives[1], rtol=1e-10, atol=1e-12)
        for dense, cached in zip(*parameter_gradients):
            self.assertTrue(torch.isfinite(cached).all())
            torch.testing.assert_close(dense, cached, rtol=1e-8, atol=1e-11)
        frozen = model.freeze()
        xf = x.detach().clone().requires_grad_(True)
        torch.testing.assert_close(spatial_gradient(frozen(xf), xf), derivatives[0], rtol=1e-10, atol=1e-12)

    def test_regrouped_second_derivatives_at_an_anchor(self):
        model = self.model()
        x = model.points[:1].detach().clone().requires_grad_(True)
        self.assertTrue(torch.autograd.gradcheck(model, (x,), eps=1e-6, atol=1e-6, rtol=1e-4))
        self.assertTrue(torch.autograd.gradgradcheck(model, (x,), eps=1e-6, atol=1e-6, rtol=1e-4))

    def test_zero_and_shared_coefficients_recover_plane_identities(self):
        model = self.model()
        x = torch.randn(11, 3, dtype=torch.float64)
        planes = cached_planes(model.query_features(x), x,
                               precompute(model.key_features(), model.points, model.normals))
        with torch.no_grad():
            model.coefficients.zero_()
        torch.testing.assert_close(model(x), planes, rtol=1e-12, atol=1e-12)
        common = torch.randn(7, dtype=torch.float64)
        with torch.no_grad():
            model.coefficients.copy_(common.expand_as(model.coefficients))
        expected = planes + (model.basis_net(x)*common).sum(-1)
        torch.testing.assert_close(model(x), expected, rtol=1e-12, atol=1e-12)

    def test_positive_floor_prevents_zero_normalization(self):
        model = self.model()
        with torch.no_grad():
            model.keys.weight.fill_(-1000)
            model.query_net[-1].weight.zero_()
            model.query_net[-1].bias.fill_(-1000)
        x = torch.randn(8, 3, dtype=torch.float64)
        self.assertTrue((model.query_features(x) > 0).all())
        self.assertTrue((model.key_features() > 0).all())
        expected = torch.full((8, 7), 1/7, dtype=x.dtype)
        torch.testing.assert_close(model.gates(x), expected, rtol=1e-12, atol=1e-12)
        self.assertTrue(torch.isfinite(model(x)).all())
        torch.testing.assert_close(model(x), model.forward_dense(x), rtol=1e-12, atol=1e-12)

    def test_frozen_snapshot_is_independent_after_live_changes(self):
        model = self.model()
        rng = torch.random.get_rng_state().clone()
        frozen = model.freeze()
        torch.testing.assert_close(torch.random.get_rng_state(), rng, rtol=0, atol=0)
        x = torch.randn(9, 3, dtype=torch.float64)
        expected = frozen(x).detach().clone()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(.2)
            model.points.add_(.1)
        torch.testing.assert_close(frozen(x), expected, rtol=0, atol=0)
        self.assertGreater((model(x)-expected).abs().max().item(), 1e-4)
        self.assertTrue(all(not parameter.requires_grad for parameter in frozen.parameters()))

    def test_training_rebuilds_aggregates_after_optimizer_step(self):
        model = self.model()
        x = torch.randn(8, 3, dtype=torch.float64)
        old = model.freeze()(x).detach()
        optimizer = torch.optim.SGD(model.parameters(), lr=.03)
        optimizer.zero_grad()
        model(x).square().mean().backward()
        optimizer.step()
        self.assertGreater((model(x)-old).abs().max().item(), 1e-6)
        torch.testing.assert_close(model(x), model.forward_dense(x), rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(model.freeze()(x), model(x), rtol=1e-12, atol=1e-12)

    def test_frozen_state_has_fixed_size_and_no_expert_arrays(self):
        small, large = self.model(4).freeze(), self.model(61).freeze()
        self.assertEqual(small.tensor_bytes(), large.tensor_bytes())
        self.assertEqual({key: value.shape for key, value in small.state_dict().items()},
                         {key: value.shape for key, value in large.state_dict().items()})
        self.assertFalse(any(key.startswith(("points", "normals", "keys", "coefficients"))
                             for key in small.state_dict()))

    def test_frozen_payload_roundtrip_with_weights_only_loader(self):
        frozen = self.model().freeze()
        memory = io.BytesIO()
        torch.save(frozen.payload(), memory)
        memory.seek(0)
        restored = FrozenKernelField.from_payload(torch.load(memory, weights_only=True))
        x = torch.randn(13, 3, dtype=torch.float64, requires_grad=True)
        before, after = frozen(x), restored(x)
        torch.testing.assert_close(after, before, rtol=0, atol=0)
        torch.testing.assert_close(spatial_gradient(after, x), spatial_gradient(before, x), rtol=0, atol=0)

    def test_snapshot_created_inside_inference_mode_still_supports_later_input_gradients(self):
        model = self.model()
        with torch.inference_mode():
            frozen = model.freeze()
            restored = FrozenKernelField.from_payload(frozen.payload())
        x = torch.randn(9, 3, dtype=torch.float64, requires_grad=True)
        dense_gradient = spatial_gradient(model.forward_dense(x), x)
        for field in (frozen, restored):
            self.assertFalse(any(torch.is_inference(value) for value in field.state_dict().values()))
            torch.testing.assert_close(spatial_gradient(field(x), x), dense_gradient, rtol=1e-10, atol=1e-12)

    def test_live_checkpoint_restores_without_prepared_data(self):
        model = self.model()
        config = {"model": "kernel", "data": "does-not-exist", "width": 9, "depth": 2,
                  "kernel_features": 5, "residual_features": 7, "query_width": 8,
                  "feature_floor": 1e-4}
        memory = io.BytesIO()
        torch.save({"config": config, "state_dict": model.state_dict()}, memory)
        memory.seek(0)
        restored = load_model(torch.load(memory, weights_only=True)).double()
        # load_model defaults to float32 like the project checkpoints; compare at that precision.
        reference = self.model().float()
        reference.load_state_dict({key: value.float() for key, value in model.state_dict().items()})
        x = torch.randn(11, 3)
        torch.testing.assert_close(restored.float()(x), reference(x), rtol=0, atol=0)

    def test_positive_feature_kernel_is_not_softmax(self):
        model = self.model()
        x = torch.tensor([[.2, -.1, .3]], dtype=torch.float64)
        raw = model.query_net(x) @ model.keys.weight.T / (5**.5)
        difference = (model.gates(x)-raw.softmax(-1)).abs().max().item()
        self.assertGreater(difference, 1e-3)

    def test_invalid_kernel_and_snapshot_parameters_are_rejected(self):
        points, normals = make_anchors(4, .6, 4)
        for settings in ({"width": 0}, {"kernel_features": 0}, {"residual_features": 0},
                         {"feature_floor": 0}, {"feature_floor": float("nan")}):
            with self.assertRaises(ValueError):
                KernelMoE(points, normals, **settings)
        with self.assertRaises(ValueError):
            KernelMoE(points, torch.zeros_like(normals))
        with self.assertRaises(ValueError):
            FrozenKernelField.from_payload({"format": "unknown"})
        payload = self.model().freeze().payload()
        payload["state_dict"]["C"] = payload["state_dict"]["C"][:, :2]
        with self.assertRaises(ValueError):
            FrozenKernelField.from_payload(payload)


if __name__ == "__main__":
    unittest.main()
