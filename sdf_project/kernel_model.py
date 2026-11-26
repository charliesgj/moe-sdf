"""A full finite-feature kernel SDF with exactly separable residuals.

The positive feature kernel is a modeling choice, not the softmax kernel. Dense
and regrouped paths describe the same model. Frozen inference snapshots retain
only fixed-size aggregates and shared networks, with no expert-sized tensors.
"""
from copy import deepcopy
from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn


def query_network(width, features):
    return nn.Sequential(nn.Linear(3, width), nn.Softplus(beta=20), nn.Linear(width, features))


def basis_network(width, depth, features):
    layers, dimension = [], 3
    for _ in range(depth):
        layers.extend([nn.Linear(dimension, width), nn.Softplus(beta=20)])
        dimension = width
    layers.append(nn.Linear(dimension, features))
    return nn.Sequential(*layers)


@dataclass
class KernelTerms:
    A: Tensor  # [m,3]
    b: Tensor  # [m]
    z: Tensor  # [m]
    C: Tensor  # [m,H]


def normalized(weights):
    denominator = weights.sum(-1, keepdim=True)
    if not torch.isfinite(denominator).all() or torch.any(denominator <= 0):
        raise ValueError("Kernel normalization must be finite and positive")
    return weights / denominator


def evaluate_terms(x, features, basis, terms):
    denominator = features @ terms.z
    if not torch.isfinite(denominator).all() or torch.any(denominator <= 0):
        raise ValueError("Kernel normalization must be finite and positive")
    plane = ((features @ terms.A) * x).sum(-1) - features @ terms.b
    residual = ((features @ terms.C) * basis).sum(-1)
    return (plane + residual) / denominator


class KernelMoE(nn.Module):
    """Learned positive query/key features and expert coefficients over h(x).

    Forward rebuilds differentiable aggregates on every call, including after
    optimizer updates. Use freeze() once after training for K-independent queries.
    """
    attention_mode = "finite-kernel"

    def __init__(self, points, normals, width=120, depth=2, kernel_features=16,
                 residual_features=32, query_width=32, feature_floor=1e-4):
        super().__init__()
        if min(width, depth, kernel_features, residual_features, query_width) < 1:
            raise ValueError("Network dimensions and depth must be positive")
        if not math.isfinite(feature_floor) or feature_floor <= 0:
            raise ValueError("Feature floor must be finite and positive")
        if points.ndim != 2 or points.shape[-1] != 3 or normals.shape != points.shape or len(points) == 0:
            raise ValueError("Nonempty matching [K,3] anchor points and normals required")
        if not torch.isfinite(points).all() or not torch.isfinite(normals).all():
            raise ValueError("Anchor points and normals must be finite")
        if torch.any(normals.norm(dim=-1) <= 1e-12):
            raise ValueError("Anchor normals must be nonzero")
        self.register_buffer("points", points.clone())
        self.register_buffer("normals", nn.functional.normalize(normals, dim=-1))
        self.query_net = query_network(query_width, kernel_features)
        self.basis_net = basis_network(width, depth, residual_features)
        self.keys = nn.Embedding(len(points), kernel_features)
        self.coefficients = nn.Parameter(torch.zeros(len(points), residual_features))
        self.feature_floor = feature_floor
        self.inference_config = {"width": width, "depth": depth,
            "kernel_features": kernel_features, "residual_features": residual_features,
            "query_width": query_width, "feature_floor": feature_floor}

    def query_features(self, x):
        return nn.functional.softplus(self.query_net(x)) + self.feature_floor

    def key_features(self):
        return nn.functional.softplus(self.keys.weight) + self.feature_floor

    def gates(self, x):
        return normalized(self.query_features(x) @ self.key_features().T)

    def forward_dense(self, x):
        weights = self.gates(x)
        planes = ((x[:, None] - self.points) * self.normals).sum(-1)
        residuals = self.basis_net(x) @ self.coefficients.T
        return (weights * (planes + residuals)).sum(-1)

    def cache_terms(self):
        """Fresh differentiable statistics; never keep them across optimizer steps."""
        features = self.key_features()
        return KernelTerms(A=features.T @ self.normals,
                           b=features.T @ (self.normals * self.points).sum(-1),
                           z=features.sum(0), C=features.T @ self.coefficients)

    def forward_cached(self, x):
        return evaluate_terms(x, self.query_features(x), self.basis_net(x), self.cache_terms())

    def forward(self, x):
        return self.forward_cached(x)

    def dense_field(self):
        return DenseKernelField(self)

    @torch.inference_mode(False)
    def freeze(self):
        """Independent snapshot: later live-model changes do not alter this field."""
        with torch.no_grad():
            return FrozenKernelField(self.query_net, self.basis_net, self.cache_terms(), self.inference_config)


class DenseKernelField(nn.Module):
    """Explicit dense reference for evaluation; retains the live K-sized model."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model.forward_dense(x)


class FrozenKernelField(nn.Module):
    """Self-contained inference field: no keys, coefficients, or anchors remain.

    Snapshot tensors are ordinary detached tensors, so input derivatives still
    work outside inference_mode. The shared-network parameters are frozen.
    """
    format = "finite-kernel-field-v1"

    def __init__(self, query_net, basis_net, terms, config):
        super().__init__()
        self.query_net = deepcopy(query_net)
        self.basis_net = deepcopy(basis_net)
        for name in ("A", "b", "z", "C"):
            self.register_buffer(name, getattr(terms, name).detach().clone())
        self.inference_config = dict(config)
        self.feature_floor = config["feature_floor"]
        m, h = config["kernel_features"], config["residual_features"]
        if self.A.shape != (m, 3) or self.b.shape != (m,) or self.z.shape != (m,) or self.C.shape != (m, h):
            raise ValueError("Frozen aggregate shapes do not match the feature dimensions")
        if not all(torch.isfinite(value).all() for value in (self.A, self.b, self.z, self.C)) or torch.any(self.z <= 0):
            raise ValueError("Frozen aggregates must be finite with positive normalizer")
        self.requires_grad_(False)
        self.eval()

    def forward(self, x):
        features = nn.functional.softplus(self.query_net(x)) + self.feature_floor
        return evaluate_terms(x, features, self.basis_net(x), self)

    def tensor_bytes(self):
        return sum(value.numel()*value.element_size() for value in self.state_dict().values())

    def payload(self):
        return {"format": self.format, "config": dict(self.inference_config),
                "state_dict": {key: value.detach().clone() for key, value in self.state_dict().items()}}

    @classmethod
    @torch.inference_mode(False)
    def from_payload(cls, payload):
        if payload.get("format") != cls.format:
            raise ValueError("Unsupported frozen-kernel field format")
        config, state = payload["config"], payload["state_dict"]
        if min(config[key] for key in ("width", "depth", "kernel_features", "residual_features", "query_width")) < 1:
            raise ValueError("Frozen network dimensions must be positive")
        if not math.isfinite(config["feature_floor"]) or config["feature_floor"] <= 0:
            raise ValueError("Frozen feature floor must be finite and positive")
        query = query_network(config["query_width"], config["kernel_features"])
        basis = basis_network(config["width"], config["depth"], config["residual_features"])
        query.to(device=state["A"].device, dtype=state["A"].dtype)
        basis.to(device=state["A"].device, dtype=state["A"].dtype)
        field = cls(query, basis, KernelTerms(**{name: state[name] for name in ("A", "b", "z", "C")}), config)
        field.load_state_dict(state)
        return field
