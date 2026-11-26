"""Independent identities, invariance, derivatives and serialization of new routing."""
import io
import unittest
import torch
from sdf_project.models import DistanceMoE,spatial_gradient
from sdf_project.surface_gate import SurfaceFrameGate


class SurfaceGateTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(27)
        self.p=torch.randn(7,3,dtype=torch.float64)
        self.n=torch.nn.functional.normalize(torch.randn_like(self.p),dim=-1)
        self.t=torch.linspace(.01,.2,7,dtype=torch.float64)
        self.x=torch.randn(11,3,dtype=torch.float64)

    def make(self,mode,**kw):
        return SurfaceFrameGate(self.p,self.n,mode=mode,thickness=self.t,**kw)

    def test_isotropic_recovers_legacy_distance_gate(self):
        legacy=DistanceMoE(self.p,self.n,sigma=.35,width=4,depth=1).double()
        # Legacy sigma was created float32; compare using its actual saved value.
        gate=self.make("isotropic",tangent_sigma=legacy.sigma.item())
        torch.testing.assert_close(gate(self.x),legacy.gates(self.x),rtol=1e-12,atol=1e-14)

    def test_equal_bandwidths_remove_directional_dependence(self):
        a=self.make("anisotropic",tangent_sigma=.08,normal_sigma=.08)
        b=SurfaceFrameGate(self.p,-self.n,mode="isotropic",tangent_sigma=.08)
        torch.testing.assert_close(a(self.x),b(self.x),rtol=1e-12,atol=1e-14)

    def test_bandwidth_cap_and_matched_isotropic_control(self):
        a=self.make("thickness-anisotropic"); b=self.make("thickness-isotropic")
        ta,na=a.bandwidths(); tb,nb=b.bandwidths()
        expected=torch.minimum(self.t*.25,torch.full_like(self.t,.05))
        torch.testing.assert_close(na,expected); torch.testing.assert_close(nb,expected)
        torch.testing.assert_close(tb,nb); torch.testing.assert_close(ta,torch.full_like(ta,.35))

    def test_rotation_invariance_and_anchor_normal_sign(self):
        q,_=torch.linalg.qr(torch.randn(3,3,dtype=torch.float64))
        for mode in SurfaceFrameGate.modes:
            original=self.make(mode)
            rotated=SurfaceFrameGate(self.p@q,self.n@q,mode=mode,thickness=self.t)
            flipped=SurfaceFrameGate(self.p,-self.n,mode=mode,thickness=self.t)
            torch.testing.assert_close(original(self.x),rotated(self.x@q),rtol=1e-10,atol=1e-12)
            # Squared projection alone does not distinguish n from -n; avoid
            # presenting this geometry gate as query-normal orientation routing.
            torch.testing.assert_close(original(self.x),flipped(self.x),rtol=0,atol=0)

    def test_two_plane_formula_and_thickness_scaled_roots(self):
        t=.02; a=t/2
        p=torch.tensor([[0,0,a],[0,0,-a]],dtype=torch.float64)
        n=torch.tensor([[0,0,1],[0,0,-1]],dtype=torch.float64)
        gate=SurfaceFrameGate(p,n,mode="thickness-anisotropic",thickness=torch.full((2,),t,dtype=p.dtype))
        x=torch.tensor([[.11,-.1,.007],[.2,.13,-.015]],dtype=p.dtype)
        sigma=t*.25
        expected=x[:,2]*torch.tanh(a*x[:,2]/sigma**2)-a
        torch.testing.assert_close(gate.tangent_plane_field(x),expected,rtol=1e-12,atol=1e-14)

    def test_full_derivatives_and_second_derivatives(self):
        gate=self.make("anisotropic",tangent_sigma=.5,normal_sigma=.3)
        x=torch.tensor([[.17,-.08,.23]],dtype=torch.float64,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(gate.tangent_plane_field,(x,),eps=1e-6,atol=1e-6,rtol=1e-4))
        self.assertTrue(torch.autograd.gradgradcheck(gate.tangent_plane_field,(x,),eps=1e-6,atol=1e-6,rtol=1e-4))
        grad=spatial_gradient(gate.tangent_plane_field(x),x)
        frozen=gate(x).detach()@gate.normals
        self.assertGreater((grad-frozen).abs().max().item(),1e-5)

    def test_content_gradient_and_finite_normalized_weights(self):
        gate=self.make("thickness-anisotropic")
        content=torch.randn(11,7,dtype=torch.float64,requires_grad=True)
        weights=gate(self.x,content)
        torch.testing.assert_close(weights.sum(-1),torch.ones(11,dtype=self.x.dtype))
        (weights*torch.arange(7,dtype=self.x.dtype)).sum().backward()
        self.assertTrue(torch.isfinite(content.grad).all())
        self.assertGreater(content.grad.abs().max().item(),0)
        extreme=gate(torch.full((2,3),20.,dtype=self.x.dtype))
        self.assertTrue(torch.isfinite(extreme).all())

    def test_payload_roundtrip_and_input_isolation(self):
        for mode in SurfaceFrameGate.modes:
            gate=self.make(mode); expected=gate(self.x)
            memory=io.BytesIO(); torch.save(gate.payload(),memory); memory.seek(0)
            restored=SurfaceFrameGate.from_payload(torch.load(memory,weights_only=True))
            torch.testing.assert_close(restored(self.x),expected,rtol=0,atol=0)
        gate=self.make("anisotropic"); saved=gate.points.clone(); self.p.add_(3)
        torch.testing.assert_close(gate.points,saved,rtol=0,atol=0)

    def test_invalid_geometry_scales_and_thickness(self):
        for kw in [{"mode":"unknown"},{"normal_sigma":0},{"tangent_sigma":float("inf")},
                   {"alpha":-1},{"mode":"thickness-anisotropic"},{"thickness":torch.zeros(7)},
                   {"thickness":torch.ones(6)},{"normals":torch.zeros_like(self.n)}]:
            options={"points":self.p,"normals":self.n,**kw}
            with self.assertRaises(ValueError): SurfaceFrameGate(**options)


if __name__=="__main__": unittest.main()
