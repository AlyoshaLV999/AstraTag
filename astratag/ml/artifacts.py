"""Self-identifying baseline head and threshold artifacts."""

from __future__ import annotations

import hashlib
import json
import pickle
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

# Keep serialized format identifiers stable for backwards compatibility with saved models.
ARTIFACT_FORMAT_V1 = "astravision-multilabel-model-v1"
ARTIFACT_FORMAT_V2 = "astravision-multilabel-model-v2"
ARTIFACT_FORMAT = ARTIFACT_FORMAT_V2
SUPPORTED_ARTIFACT_FORMATS = (ARTIFACT_FORMAT_V1, ARTIFACT_FORMAT_V2)
CHECKPOINT_FORMAT = "astravision-multilabel-resume-v2"


def _content_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")


def _update_tensor_digest(digest: Any, name: str, tensor: torch.Tensor) -> None:
    digest.update(_content_bytes((name, str(tensor.dtype), tuple(tensor.shape))))
    bytes_view = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    digest.update(memoryview(bytes_view.numpy()))


def stamp_artifact(payload: dict[str, Any]) -> None:
    """Record separate hashes for the trained head and its decision policy."""
    metadata = {
        name: payload[name]
        for name in ("format", "snapshot_sha256", "catalog_id", "encoder", "tags")
    }
    if "training_evidence" in payload:
        metadata["training_evidence"] = payload["training_evidence"]
    if "head_config" in payload:
        metadata["head_config"] = payload["head_config"]
    if "lora_config" in payload:
        metadata["lora_config"] = payload["lora_config"]
    digest = hashlib.sha256(_content_bytes(metadata))
    for name, tensor in sorted(payload["head_state"].items()):
        _update_tensor_digest(digest, name, tensor)
    if "lora_state" in payload:
        for name, tensor in sorted(payload["lora_state"].items()):
            _update_tensor_digest(digest, f"lora:{name}", tensor)
    if "prototypes" in payload:
        _update_tensor_digest(digest, "prototypes", payload["prototypes"])
    payload["model_version"] = digest.hexdigest()
    threshold_digest = hashlib.sha256(
        _content_bytes((payload["thresholds"], payload["calibration_policy"]))
    )
    if "similarity_thresholds" in payload:
        _update_tensor_digest(
            threshold_digest, "similarity_thresholds", payload["similarity_thresholds"]
        )
    payload["threshold_version"] = threshold_digest.hexdigest()


def read_artifact(path: Path) -> dict[str, Any]:
    """Load and verify a multi-label inference artifact on CPU."""
    payload = load_weights(path)
    if not isinstance(payload, dict) or payload.get("format") not in SUPPORTED_ARTIFACT_FORMATS:
        raise ValueError(f"Unsupported multi-label model artifact: {path}")
    original_versions = (payload.get("model_version"), payload.get("threshold_version"))
    try:
        _validate_artifact(payload)
        stamp_artifact(payload)
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid multi-label model artifact {path}: {error}") from error
    if (payload["model_version"], payload["threshold_version"]) != original_versions:
        raise ValueError(f"Multi-label model or threshold digest mismatch: {path}")
    return payload


def load_weights(path: Path) -> object:
    """Read a tensor artifact without using Python's unrestricted pickle loader."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except (EOFError, OSError, RuntimeError, pickle.UnpicklingError) as error:
        raise ValueError(f"Cannot read multi-label artifact {path}: {error}") from error


def _validate_artifact(payload: Mapping[str, Any]) -> None:
    tag_ids = [tag["id"] for tag in payload["tags"]]
    if not tag_ids or any(type(tag) is not int or tag < 1 for tag in tag_ids):
        raise ValueError("Artifact requires positive integer tag IDs")
    if tag_ids != sorted(set(tag_ids)) or set(payload["thresholds"]) != {
        str(tag) for tag in tag_ids
    }:
        raise ValueError("Invalid ordered tag IDs or threshold keys")
    policy = payload["calibration_policy"]
    precision = policy["target_observed_precision"]
    support = policy["min_accepted_known_groups"]
    if type(precision) not in (int, float) or not 0 < precision <= 1:
        raise ValueError("Calibration precision target must be in (0, 1]")
    if type(support) is not int or support < 1:
        raise ValueError("Calibration requires a positive minimum group count")
    for threshold in payload["thresholds"].values():
        probability = threshold["threshold"]
        if threshold["status"] == "ready":
            if not isinstance(probability, (float, int)) or not 0 <= probability <= 1:
                raise ValueError("Ready threshold must be finite and in [0, 1]")
        elif probability is not None:
            raise ValueError("Inactive threshold must be null")
    for key, digest in payload.get("training_evidence", {}).items():
        if (
            key not in payload["thresholds"]
            or payload["thresholds"][key]["status"] == "no_training_support"
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)
        ):
            raise ValueError("Invalid label evidence digest")
    head = payload["head_state"]
    if not all(
        torch.is_floating_point(tensor) and torch.isfinite(tensor).all() for tensor in head.values()
    ):
        raise ValueError("Head tensors must be finite real floating-point values")
    if payload["format"] == ARTIFACT_FORMAT_V1:
        feature_size = payload["encoder"]["hidden_size"]
        if (
            set(head) != {"weight", "bias"}
            or head["weight"].shape != (len(tag_ids), feature_size)
            or head["bias"].shape != (len(tag_ids),)
        ):
            raise ValueError("Head tensor dimensions do not match the vocabulary and encoder")
        return
    head_config = payload["head_config"]
    feature_dim = int(head_config["feature_dim"])
    hidden_dim = int(head_config["hidden_dim"])
    embed_dim = int(head_config["embed_dim"])
    expected_shapes = {
        "proj.0.weight": (feature_dim,),
        "proj.0.bias": (feature_dim,),
        "proj.1.weight": (hidden_dim, feature_dim),
        "proj.4.weight": (embed_dim, hidden_dim),
        "weight": (len(tag_ids), embed_dim),
        "bias": (len(tag_ids),),
    }
    if set(head) != set(expected_shapes) or any(
        head[name].shape != shape for name, shape in expected_shapes.items()
    ):
        raise ValueError("Metric head tensor dimensions do not match head_config")
    prototypes = payload["prototypes"]
    gates = payload["similarity_thresholds"]
    if (
        not isinstance(prototypes, torch.Tensor)
        or not isinstance(gates, torch.Tensor)
        or prototypes.shape != (len(tag_ids), embed_dim)
        or gates.shape != (len(tag_ids),)
        or not torch.isfinite(prototypes).all()
        or not torch.isfinite(gates).all()
    ):
        raise ValueError("Invalid prototype or similarity gate tensors")
    if "lora_config" in payload or "lora_state" in payload:
        lora_cfg = payload.get("lora_config")
        lora_state = payload.get("lora_state")
        if (
            not isinstance(lora_cfg, Mapping)
            or not isinstance(lora_state, Mapping)
            or not lora_state
            or not isinstance(lora_cfg.get("target_modules"), list)
            or not lora_cfg["target_modules"]
        ):
            raise ValueError("Invalid LoRA configuration or empty LoRA state")
        if not all(
            isinstance(tensor, torch.Tensor)
            and torch.is_floating_point(tensor)
            and torch.isfinite(tensor).all()
            for tensor in lora_state.values()
        ):
            raise ValueError("LoRA tensors must be finite floating-point values")


def metric_head_config(feature_dim: int) -> dict[str, int | float]:
    """Select metric MLP dimensions appropriate for real ViT features or tiny synthetic encoders."""
    if feature_dim >= 512:
        return {
            "feature_dim": feature_dim,
            "hidden_dim": 1024,
            "embed_dim": 512,
            "dropout": 0.25,
            "scale": 16.0,
        }
    return {
        "feature_dim": feature_dim,
        "hidden_dim": max(16, feature_dim),
        "embed_dim": max(8, feature_dim),
        "dropout": 0.0,
        "scale": 12.0,
    }


class MetricMultiLabelHead(nn.Module):
    """LayerNorm + 2-layer GELU metric projection with L2 cosine multi-label logits."""

    def __init__(
        self,
        feature_dim: int,
        num_tags: int,
        *,
        hidden_dim: int,
        embed_dim: int,
        dropout: float = 0.25,
        scale: float = 16.0,
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.embed_dim = embed_dim
        self.dropout = dropout
        self.scale = scale
        self.proj = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim, bias=False),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim, bias=False),
        )
        self.weight = nn.Parameter(torch.empty(num_tags, embed_dim))
        self.bias = nn.Parameter(torch.zeros(num_tags))
        nn.init.xavier_uniform_(self.weight)

    def embed(self, features: torch.Tensor) -> torch.Tensor:
        """Project encoder features onto the L2-normalized metric hypersphere."""
        return F.normalize(self.proj(features.float()).float(), dim=-1, eps=1e-6)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return unit metric embeddings and scaled cosine multi-label logits."""
        embeddings = self.embed(features)
        unit_weight = F.normalize(self.weight.float(), dim=-1, eps=1e-6)
        logits = F.linear(embeddings, unit_weight) * self.scale + self.bias.float()
        return embeddings, logits
