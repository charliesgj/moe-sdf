"""Fixed surface-frame routing for controlled thin-wall mechanism experiments.

This is a dense O(K) gate, not a cached kernel. Thickness is supplied per anchor;
this module neither estimates it nor queries a ground-truth surface at inference.
Existing DistanceMoE/AttentionMoE models and checkpoint formats are unchanged.
"""
import math
import torch
from torch import nn


class SurfaceFrameGate(nn.Module):
    modes={"isotropic","anisotropic","thickness-anisotropic","thickness-isotropic"}
    format="surface-frame-gate-v1"

    def __init__(self,points,normals,mode="isotropic",tangent_sigma=.35,
                 normal_sigma=.05,thickness=None,alpha=.25):
        super().__init__()
        if mode not in self.modes: raise ValueError("Unknown surface-frame mode")
        if any(not math.isfinite(v) or v<=0 for v in [tangent_sigma,normal_sigma,alpha]):
            raise ValueError("Bandwidths and thickness ratio must be finite and positive")
        if points.ndim!=2 or points.shape[1]!=3 or len(points)==0 or normals.shape!=points.shape:
            raise ValueError("Nonempty matching [K,3] anchors and normals required")
        if not torch.is_floating_point(points) or normals.dtype!=points.dtype or normals.device!=points.device:
            raise ValueError("Anchors/normals need matching floating dtype and device")
        if not torch.isfinite(points).all() or not torch.isfinite(normals).all() or torch.any(normals.norm(dim=-1)<=1e-12):
            raise ValueError("Finite anchors and nonzero finite normals required")
        t=points.new_empty(0) if thickness is None else torch.as_tensor(thickness,dtype=points.dtype,device=points.device)
        if thickness is not None and (t.shape!=(len(points),) or not torch.isfinite(t).all() or torch.any(t<=0)):
            raise ValueError("Thickness must be finite positive [K]")
        if mode.startswith("thickness-") and thickness is None:
            raise ValueError("Thickness-constrained modes require per-anchor thickness")
        self.register_buffer("points",points.detach().clone())
        self.register_buffer("normals",nn.functional.normalize(normals.detach(),dim=-1).clone())
        self.register_buffer("thickness",t.detach().clone())
        self.register_buffer("base_tangent_sigma",points.new_tensor(tangent_sigma))
        self.register_buffer("base_normal_sigma",points.new_tensor(normal_sigma))
        self.mode=mode; self.alpha=alpha
        self.config={"mode":mode,"tangent_sigma":tangent_sigma,"normal_sigma":normal_sigma,"alpha":alpha}

    def bandwidths(self):
        tangent=self.base_tangent_sigma.expand(len(self.points))
        normal=self.base_normal_sigma.expand(len(self.points))
        if self.mode=="isotropic": normal=tangent
        if self.mode.startswith("thickness-"):
            normal=torch.minimum(normal,self.alpha*self.thickness)
            if self.mode=="thickness-isotropic": tangent=normal
        return tangent,normal

    def logits(self,x,content_logits=None):
        if x.ndim!=2 or x.shape[1]!=3 or x.dtype!=self.points.dtype or x.device!=self.points.device:
            raise ValueError("Queries need matching floating [B,3] dtype/device")
        if not torch.isfinite(x).all(): raise ValueError("Queries must be finite")
        delta=x[:,None,:]-self.points[None,:,:]
        normal_offset=(delta*self.normals).sum(-1)
        tangent_offset=delta-normal_offset[...,None]*self.normals
        tangent,normal=self.bandwidths()
        penalty=.5*((tangent_offset/tangent[None,:,None]).square().sum(-1)
                    +(normal_offset/normal[None,:]).square())
        if content_logits is None: return -penalty
        if content_logits.shape!=penalty.shape or content_logits.dtype!=x.dtype or content_logits.device!=x.device:
            raise ValueError("Content logits must match [B,K] dtype/device")
        if not torch.isfinite(content_logits).all(): raise ValueError("Content logits must be finite")
        return content_logits-penalty

    def forward(self,x,content_logits=None):
        return torch.softmax(self.logits(x,content_logits),dim=-1)

    def tangent_plane_field(self,x,content_logits=None):
        planes=((x[:,None,:]-self.points)*self.normals).sum(-1)
        return (self(x,content_logits)*planes).sum(-1)

    def payload(self):
        return {"format":self.format,"config":dict(self.config),
                "state_dict":{k:v.detach().clone() for k,v in self.state_dict().items()}}

    @classmethod
    def from_payload(cls,payload):
        if payload.get("format")!=cls.format: raise ValueError("Unknown gate payload format")
        state=payload["state_dict"]
        gate=cls(state["points"],state["normals"],thickness=state["thickness"] if state["thickness"].numel() else None,**payload["config"])
        gate.load_state_dict(state)
        return gate
