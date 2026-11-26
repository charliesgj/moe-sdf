"""Gate entropy and utilization on an explicitly supplied query distribution."""
import math
import torch


@torch.inference_mode()
def gate_statistics(model, queries):
    """No sampling or mutable model state. Return JSON-compatible diagnostics.

    Low marginal usage means less than one percent of an equal-share allocation.
    That threshold is descriptive; entropy/utilization do not establish SDF quality.
    """
    if not hasattr(model, "gates"):
        return None
    if len(queries) == 0:
        raise ValueError("Gate diagnostics require at least one query")
    weights = torch.cat([model.gates(chunk) for chunk in queries.split(1024)])
    if not torch.isfinite(weights).all():
        raise ValueError("Gate diagnostics received nonfinite weights")
    tiny = torch.finfo(weights.dtype).tiny
    mean_entropy = -(weights * weights.clamp_min(tiny).log()).sum(-1).mean()
    marginal = weights.mean(0)
    marginal_entropy = -(marginal * marginal.clamp_min(tiny).log()).sum()
    count = weights.shape[-1]
    result = {"mode": getattr(model, "attention_mode", "distance"), "queries": len(queries),
              "experts": count, "mean_entropy_nats": mean_entropy.item(),
              "normalized_mean_entropy": mean_entropy.item() / math.log(count) if count > 1 else 0.,
              "effective_experts_per_query": mean_entropy.exp().item(),
              "mean_max_weight": weights.max(-1).values.mean().item(),
              "marginal_mass": marginal.tolist(),
              "effective_experts_marginal": marginal_entropy.exp().item(),
              "low_usage_threshold": .01 / count,
              "low_usage_experts": int((marginal < .01 / count).sum().item())}
    if getattr(model, "attention_mode", None) != "content" and hasattr(model, "sigma"):
        sigma = model.effective_sigma() if hasattr(model, "effective_sigma") else model.sigma
        result["distance_sigma"] = sigma.item()
    return result
