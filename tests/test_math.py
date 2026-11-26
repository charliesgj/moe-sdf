"""Mathematical invariants and derivative checks, run with unittest."""
import unittest
import torch
from sdf_project.geometry import sphere_sdf, make_anchors
from sdf_project.models import DistanceMoE, spatial_gradient
from sdf_project.linear_attention import precompute, cached_planes, dense_planes


class MathTests(unittest.TestCase):
    def test_sphere_sign_and_eikonal(self):
        x = torch.tensor([[0.3, 0., 0.], [0.6, 0., 0.], [0.8, 0.2, 0.]], dtype=torch.float64, requires_grad=True)
        y = sphere_sdf(x)
        self.assertLess(y[0].item(), 0)
        self.assertAlmostEqual(y[1].item(), 0)
        self.assertGreater(y[2].item(), 0)
        grad = spatial_gradient(y, x)
        torch.testing.assert_close(grad.norm(dim=-1), torch.ones(3, dtype=x.dtype))
        torch.testing.assert_close(grad, torch.nn.functional.normalize(x, dim=-1))

    def test_local_plane_is_not_global_sphere_distance(self):
        p = torch.tensor([0.6, 0., 0.], dtype=torch.float64)
        n = torch.tensor([1., 0., 0.], dtype=torch.float64)
        radial = torch.tensor([0.8, 0., 0.], dtype=torch.float64)
        self.assertAlmostEqual(sphere_sdf(radial).item(), torch.dot(n, radial - p).item())
        tangent_offset = torch.tensor([0.6, 0.1, 0.], dtype=torch.float64)
        self.assertAlmostEqual(torch.dot(n, tangent_offset - p).item(), 0)
        self.assertGreater(sphere_sdf(tangent_offset).item(), 0)

    def test_full_mixture_gradient_matches_finite_difference(self):
        torch.manual_seed(3)
        p, n = make_anchors(4, 0.6, 3)
        model = DistanceMoE(p.double(), n.double(), width=8, depth=1).double()
        x = torch.tensor([[0.23, -0.11, 0.48]], dtype=torch.float64, requires_grad=True)
        weights = model.gates(x)
        torch.testing.assert_close(weights.sum(-1), torch.ones(1, dtype=x.dtype))
        self.assertTrue((weights > 0).all())
        grad = spatial_gradient(model(x), x)
        finite = torch.empty_like(x)
        h = 1e-6
        with torch.no_grad():
            for i in range(3):
                delta = torch.zeros_like(x)
                delta[0, i] = h
                finite[0, i] = (model(x + delta) - model(x - delta)).item() / (2*h)
        torch.testing.assert_close(grad, finite, atol=1e-8, rtol=1e-7)
        # At initialization residuals are zero; the gate derivative matters.
        frozen_gate_gradient = weights.detach() @ model.normals
        self.assertGreater((grad - frozen_gate_gradient).abs().max().item(), 1e-3)
        # Eikonal training differentiates input gradients through parameters.
        x2 = x.detach().requires_grad_(True)
        g2 = spatial_gradient(model(x2), x2, create_graph=True)
        (g2.norm(dim=-1) - 1).square().mean().backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads))

    def test_cached_kernel_planes_equal_dense_and_shared_residual(self):
        torch.manual_seed(2)
        x, p = torch.randn(9, 3, dtype=torch.float64), torch.randn(11, 3, dtype=torch.float64)
        n = torch.nn.functional.normalize(p, dim=-1)
        q, k = torch.rand(9, 7, dtype=torch.float64) + .1, torch.rand(11, 7, dtype=torch.float64) + .1
        cache = precompute(k, p, n)
        dense = dense_planes(q, k, x, p, n)
        cached = cached_planes(q, x, cache)
        torch.testing.assert_close(dense, cached, atol=1e-12, rtol=1e-12)
        shared = x.square().sum(-1)
        weights = q @ k.T
        weights /= weights.sum(-1, keepdim=True)
        plane = ((x[:, None] - p) * n).sum(-1)
        mixture = (weights * (plane + shared[:, None])).sum(-1)
        torch.testing.assert_close(mixture, cached + shared, atol=1e-12, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
