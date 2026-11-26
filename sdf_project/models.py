"""Global MLP and local residual experts with distance or learned attention gates."""
import math
import torch
from torch import Tensor, nn
from .geometry import make_anchors


class MLP(nn.Module):
    def __init__(self, width: int = 64, depth: int = 3, zero_output: bool = False):
        super().__init__()
        layers = []
        dim = 3
        for _ in range(depth):
            layers.extend([nn.Linear(dim, width), nn.Softplus(beta=20)])
            dim = width
        output = nn.Linear(dim, 1)
        if zero_output:
            nn.init.zeros_(output.weight)
            nn.init.zeros_(output.bias)
        layers.append(output)
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x).squeeze(-1)


class DistanceMoE(nn.Module):
    def __init__(self, points: Tensor, normals: Tensor, sigma: float = 0.35,
                 width: int = 32, depth: int = 2):
        super().__init__()
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        self.register_buffer("points", points.clone())
        self.register_buffer("normals", nn.functional.normalize(normals, dim=-1))
        self.register_buffer("sigma", torch.tensor(float(sigma)))
        # Separate parameters for every expert. Final layer starts at zero,
        # so the initial model is a weighted collection of tangent planes.
        self.experts = nn.ModuleList([
            MLP(width, depth, zero_output=True) for _ in range(len(points))
        ])

    def gates(self, x: Tensor) -> Tensor:
        delta = x[:, None, :] - self.points[None, :, :]  # [B,K,3]
        logits = -delta.square().sum(-1) / (2 * self.sigma.square())
        return torch.softmax(logits, dim=-1)  # [B,K]; stable normalization

    def forward(self, x: Tensor) -> Tensor:
        delta = x[:, None, :] - self.points[None, :, :]
        plane = (delta * self.normals[None, :, :]).sum(-1)  # [B,K]
        residual = torch.stack([
            expert(delta[:, j, :]) for j, expert in enumerate(self.experts)
        ], dim=-1)
        # Keep gates attached: d/dx of the full mixture includes d(gates)/dx.
        return (self.gates(x) * (plane + residual)).sum(-1)


class AttentionMoE(DistanceMoE):
    """Learn q(x)/expert keys; optionally add fixed or learned Gaussian decay.

    Experts and anchors are identical to DistanceMoE. Gaussian decay uses squared
    distance directly, keeping derivatives smooth even exactly at an anchor.
    All expert evaluations remain dense in K; this is not a cached kernel model.
    """
    sigma_floor = 1e-4

    def __init__(self, points: Tensor, normals: Tensor, sigma: float = .35,
                 width: int = 32, depth: int = 2, attention_dim: int = 16,
                 query_width: int = 32, temperature: float | None = None,
                 attention_mode: str = "learned"):
        if attention_mode not in {"content", "fixed", "learned"}:
            raise ValueError("Attention mode must be content, fixed, or learned")
        if attention_dim < 1 or query_width < 1:
            raise ValueError("Attention dimension and query width must be positive")
        temperature = math.sqrt(attention_dim) if temperature is None else temperature
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Attention temperature must be finite and positive")
        if not math.isfinite(sigma) or sigma <= 0:
            raise ValueError("sigma must be finite and positive")
        if attention_mode == "learned" and sigma <= self.sigma_floor:
            raise ValueError("Initial learned sigma must exceed 0.0001")
        # Build experts first, preserving their same-seed initialization across gates.
        super().__init__(points, normals, sigma, width, depth)
        self.attention_mode = attention_mode
        self.register_buffer("temperature", self.sigma.new_tensor(temperature))
        self.query_net = nn.Sequential(nn.Linear(3, query_width), nn.Softplus(beta=20),
                                       nn.Linear(query_width, attention_dim))
        self.keys = nn.Embedding(len(points), attention_dim)
        if attention_mode == "learned":
            value = sigma - self.sigma_floor
            # Stable inverse softplus; initialize the effective scale at sigma.
            raw = value + math.log(-math.expm1(-value))
            self.raw_sigma = nn.Parameter(self.sigma.new_tensor(raw))
        else:
            self.register_parameter("raw_sigma", None)

    def effective_sigma(self) -> Tensor:
        if self.raw_sigma is None:
            return self.sigma
        return nn.functional.softplus(self.raw_sigma) + self.sigma_floor

    def gate_logits(self, x: Tensor) -> Tensor:
        content = self.query_net(x) @ self.keys.weight.T / self.temperature
        if self.attention_mode == "content":
            return content
        distance2 = (x[:, None, :] - self.points[None, :, :]).square().sum(-1)
        return content - distance2 / (2 * self.effective_sigma().square())

    def gates(self, x: Tensor) -> Tensor:
        return torch.softmax(self.gate_logits(x), dim=-1)


def build_model(config: dict, anchors=None) -> nn.Module:
    if config["model"] == "baseline":
        return MLP(config["width"], config["depth"])
    if config["model"] not in {"moe", "attention", "kernel"}:
        raise ValueError("Choose baseline, moe, attention, or kernel")
    if anchors is not None:
        points, normals = anchors
    elif config.get("data"):
        raise ValueError("Mesh MoE requires training anchors or saved checkpoint anchors")
    else:
        points, normals = make_anchors(config["experts"], config["radius"],
                                      config["seed"] + 100, config["anchors"],
                                      config.get("anchor_normal_weight", .2))
    if config["model"] == "kernel":
        from .kernel_model import KernelMoE
        return KernelMoE(points, normals, config["width"], config["depth"],
                         config.get("kernel_features", 16), config.get("residual_features", 32),
                         config.get("query_width", 32), config.get("feature_floor", 1e-4))
    if config["model"] == "attention":
        return AttentionMoE(points, normals, config["sigma"], config["width"], config["depth"],
                            config.get("attention_dim", 16), config.get("query_width", 32),
                            config.get("attention_temperature"), config.get("attention_mode", "learned"))
    return DistanceMoE(points, normals, config["sigma"], config["width"], config["depth"])


def load_model(checkpoint):
    state = checkpoint["state_dict"]
    anchors = (state["points"], state["normals"]) if "points" in state else None
    model = build_model(checkpoint["config"], anchors=anchors)
    model.load_state_dict(state)
    return model


def spatial_gradient(values: Tensor, x: Tensor, create_graph: bool = False) -> Tensor:
    return torch.autograd.grad(values.sum(), x, create_graph=create_graph)[0]
