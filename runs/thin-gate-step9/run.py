"""Frozen gating-only slab/spherical-shell sweep, with exact analytic controls."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from scipy.optimize import brentq

OUT=Path(__file__).resolve().parent; ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT))
from sdf_project.journal import record,sha256
from sdf_project.surface_gate import SurfaceFrameGate


def rotation(seed):
    rng=np.random.default_rng(seed); q,r=np.linalg.qr(rng.normal(size=(3,3)))
    q=q*np.sign(np.diag(r))[None,:]
    if np.linalg.det(q)<0: q[:,0]*=-1
    return q


def directions(count,seed):
    i=np.arange(count); z=1-2*(i+.5)/count; a=np.pi*(3-np.sqrt(5))*i
    return np.column_stack([np.sqrt(1-z*z)*np.cos(a),np.sqrt(1-z*z)*np.sin(a),z])@rotation(seed)


def uniform_directions(count,rng):
    x=rng.normal(size=(count,3)); return x/np.linalg.norm(x,axis=1,keepdims=True)


def slab_anchors(t):
    u=np.array([-.45,-.15,.15,.45]); x,y=np.meshgrid(u,u,indexing="ij")
    top=np.column_stack([x.ravel(),y.ravel(),np.full(16,t/2)])
    bottom=top.copy(); bottom[:,2]*=-1
    return np.concatenate([top,bottom]),np.concatenate([np.tile([0.,0.,1.],(16,1)),np.tile([0.,0.,-1.],(16,1))])


def shell_anchors(t,count,seed,R=.6):
    d=directions(count//2,seed)
    return np.concatenate([R*d,(R-t)*d]),np.concatenate([d,-d]),d


def gate_for(p,n,t,mode):
    return SurfaceFrameGate(torch.from_numpy(p),torch.from_numpy(n),mode=mode,
                            tangent_sigma=.35,normal_sigma=.05,thickness=np.full(len(p),t),alpha=.25)


def evaluate(gate,x,R,t):
    parts={k:[] for k in ["tangent-plane","exact-sheet","outer_mass","effective_experts"]}
    half=len(gate.points)//2
    with torch.inference_mode():
        for values in torch.from_numpy(x).split(1024):
            w=gate(values); r=values.norm(dim=-1); outer=w[:,:half].sum(-1)
            plane=((values[:,None]-gate.points)*gate.normals).sum(-1)
            parts["tangent-plane"].append((w*plane).sum(-1).numpy())
            parts["exact-sheet"].append((outer*(r-R)+(1-outer)*(R-t-r)).numpy())
            parts["outer_mass"].append(outer.numpy())
            parts["effective_experts"].append((-(w*w.clamp_min(torch.finfo(w.dtype).tiny).log()).sum(-1)).exp().numpy())
    return {k:np.concatenate(v) for k,v in parts.items()}


def roots(r,y):
    values=list(r[y==0])
    for i in np.flatnonzero(y[:-1]*y[1:]<0):
        values.append(r[i]-y[i]*(r[i+1]-r[i])/(y[i+1]-y[i]))
    ordered=[]
    for value in sorted(values):
        if not ordered or value-ordered[-1]>1e-8: ordered.append(float(value))
    return ordered


def main():
    torch.set_num_threads(1)
    if (OUT/"results.json").exists(): raise ValueError("Preserve prior sweep")
    plan=json.loads((OUT/"plan.json").read_text()); modes=list(plan["modes"])
    identity={"plan_sha256":sha256(OUT/"plan.json"),"runner_sha256":sha256(Path(__file__)),
              "gate_sha256":sha256(ROOT/"sdf_project/surface_gate.py")}
    (OUT/"identity.json").write_text(json.dumps(identity,indent=2)+"\n")
    record("Thin-wall gate sweep started","Fixed gates and analytic geometry; zero residuals. Two-plane tanh identity and exact-sheet spherical control isolate routing from tangent curvature. Thickness is supplied exactly; no real-mesh inference or frozen-test access.",identity,OUT)
    plane_rows=[]; shell_rows=[]
    for t in plan["thicknesses"]:
        for seed in plan["geometry_sampling_seeds"]:
            p,n=slab_anchors(t); rng=np.random.default_rng(seed+3000)
            xy=rng.uniform(-.6,.6,(512,2))
            surface=np.concatenate([np.column_stack([xy,np.full(512,t/2)]),np.column_stack([xy,np.full(512,-t/2)])])
            normals=np.concatenate([np.tile([0,0,1],(512,1)),np.tile([0,0,-1],(512,1))])
            offset=np.concatenate([surface+.1*t*normals,surface-.1*t*normals])
            truth=np.abs(offset[:,2])-t/2
            for mode in modes:
                gate=gate_for(p,n,t,mode)
                with torch.inference_mode():
                    pred=gate.tangent_plane_field(torch.from_numpy(offset)).numpy()
                    weights=gate(torch.from_numpy(surface)).numpy()
                    values=gate.tangent_plane_field(torch.from_numpy(surface)).numpy()
                    z=np.linspace(-1,1,1001); q=np.column_stack([np.zeros_like(z),np.zeros_like(z),z])
                    actual=gate.tangent_plane_field(torch.from_numpy(q)).numpy()
                    sigma=gate.bandwidths()[1][0].item()
                    expected=z*np.tanh((t/2)*z/sigma**2)-t/2
                    np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=1e-12)
                def field(z):
                    with torch.inference_mode(): return gate.tangent_plane_field(torch.tensor([[0.,0.,z]],dtype=torch.float64)).item()
                positive=brentq(field,0,1,xtol=1e-14)
                relative=abs(2*positive-t)/t
                plane_rows.append({"thickness":t,"seed":seed,"mode":mode,"positive_root":positive,"negative_root":-positive,
                    "relative_thickness_error":relative,"boundary_recovered":relative<=.005,
                    "offset_balanced_sign_accuracy":float(.5*((pred[truth>0]>0).mean()+(pred[truth<0]<0).mean())),
                    "mean_surface_abs_sdf_over_t":float(np.abs(values).mean()/t),
                    "mean_wrong_sheet_mass":float(.5*(weights[:512,16:].sum(-1).mean()+weights[512:,:16].sum(-1).mean())),
                    "normal_sigma":sigma,"effective_experts_mean":float(np.exp(-(weights*np.log(np.maximum(weights,1e-300))).sum(-1)).mean())})
    (OUT/"plane_results.json").write_text(json.dumps(plane_rows,indent=2)+"\n")
    R=.6
    for t in plan["thicknesses"]:
        for count in plan["shell"]["experts_total"]:
            for seed in plan["geometry_sampling_seeds"]:
                p,n,anchor_d=shell_anchors(t,count,seed,R)
                rng=np.random.default_rng(seed+4000); probe=uniform_directions(512,rng)
                surface=np.concatenate([R*probe,(R-t)*probe]); normals=np.concatenate([probe,-probe])
                offset=np.concatenate([surface+.1*t*normals,surface-.1*t*normals])
                offset_truth=np.abs(np.linalg.norm(offset,axis=1)-(R-t/2))-t/2
                query=uniform_directions(2048,rng)*(R-t/2+rng.uniform(-1.5*t,1.5*t,(2048,1)))
                truth=np.abs(np.linalg.norm(query,axis=1)-(R-t/2))-t/2
                radii=np.unique(np.concatenate([np.linspace(.05,.95,257),np.linspace(max(.01,R-3*t),R+2*t,513)]))
                ray_d=directions(16,seed+5000); profile=(ray_d[:,None,:]*radii[None,:,None]).reshape(-1,3)
                x=np.concatenate([profile,surface,offset,query]); P=len(profile); S=len(surface); O=len(offset)
                coverage=R*(1-np.max(probe@anchor_d.T,axis=1))/t
                for mode in modes:
                    gate=gate_for(p,n,t,mode); out=evaluate(gate,x,R,t)
                    wrong=.5*(1-out["outer_mass"][P:P+512].mean()+out["outer_mass"][P+512:P+S].mean())
                    for field_name in ["tangent-plane","exact-sheet"]:
                        values=out[field_name]; profiles=values[:P].reshape(16,len(radii))
                        roots_per_ray=[roots(radii,y) for y in profiles]
                        successes=[]; errors=[]; hist={}
                        for rr in roots_per_ray:
                            hist[str(len(rr))]=hist.get(str(len(rr)),0)+1
                            error=max(abs(rr[0]-(R-t)),abs(rr[1]-R))/t if len(rr)==2 else None
                            width=abs((rr[1]-rr[0])/t-1) if len(rr)==2 else None
                            successes.append(len(rr)==2 and error<=.05 and width<=.05)
                            if error is not None: errors.append(error)
                        pv=values[P+S:P+S+O]; qv=values[P+S+O:]
                        row={"thickness":t,"experts":count,"seed":seed,"mode":mode,"expert_values":field_name,
                            "ray_successes":sum(successes),"rays":16,"all_rays_recover":bool(all(successes)),
                            "ray_root_count_distribution":hist,"two_root_rays":len(errors),
                            "mean_boundary_error_over_t_for_two_root_rays":float(np.mean(errors)) if errors else None,
                            "offset_balanced_sign_accuracy":float(.5*((pv[offset_truth>0]>0).mean()+(pv[offset_truth<0]<0).mean())),
                            "query_mae":float(np.abs(qv-truth).mean()),"query_mae_over_t":float(np.abs(qv-truth).mean()/t),
                            "mean_surface_abs_sdf_over_t":float(np.abs(values[P:P+S]).mean()/t),
                            "mean_wrong_sheet_mass":float(wrong),"coverage_bias_over_t_mean":float(coverage.mean()),
                            "coverage_bias_over_t_max":float(coverage.max()),"effective_experts_on_surface":float(out["effective_experts"][P:P+S].mean()),
                            "roots_per_ray":roots_per_ray}
                        shell_rows.append(row)
                (OUT/"progress.json").write_text(json.dumps({"plane_cells":len(plane_rows),"shell_fields":len(shell_rows),"last":[t,count,seed]})+"\n")
            print("Shell cases completed",t,count,flush=True)
    axis=np.linspace(-.8,.8,257); X,Y=np.meshgrid(axis,axis,indexing="xy")
    points=np.column_stack([X.ravel(),Y.ravel(),np.zeros(X.size)])
    p,n,_=shell_anchors(.04,128,0,R); slices={"axis":axis,"true":(np.abs(np.hypot(X,Y)-(R-.02))-.02)}
    for mode in modes:
        out=evaluate(gate_for(p,n,.04,mode),points,R,.04)
        for kind in ["tangent-plane","exact-sheet"]: slices[mode+"_"+kind]=out[kind].reshape(X.shape)
    np.savez_compressed(OUT/"slice_fields.npz",**slices)
    assert len(plane_rows)==60 and len(shell_rows)==360
    (OUT/"results.json").write_text(json.dumps({"plane":plane_rows,"shell":shell_rows},indent=2)+"\n")
    record("Thin-wall gate sweep completed","All60 plane cells and180 shell cells with two expert controls completed; all16-ray outcomes retained. No new trained reconstruction or whole-mesh topology claim.",{"plane_cells":60,"shell_fields":360,"results_sha256":sha256(OUT/"results.json")},OUT)
    print("Sweep complete",flush=True)


if __name__=="__main__": main()
