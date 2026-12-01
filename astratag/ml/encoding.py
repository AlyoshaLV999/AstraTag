"""Verified full-frame image preprocessing and a frozen DINOv3 encoder."""

from __future__ import annotations

import hashlib
import logging
import os
import re
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import torch
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as F
from torchvision import transforms

from ..core.common import IMAGENET_MEAN, IMAGENET_STD, ProjectError, amp_dtype, atomic_write_text
from ..core.preprocessing import MAX_PIXELS, SquareLetterbox

PREPROCESSING_VERSION = "rgb-exif-letterbox-imagenet-v1"
FEATURE_MODE_V1 = "cls-v1"
FEATURE_MODE_V2 = "cls-patch-mean-max-v2"
DEFAULT_VITL_MODEL = "facebook/dinov3-vitl16-pretrain-lvd1689m"
DEFAULT_VITB_MODEL = "facebook/dinov3-vitb16-pretrain-lvd1689m"
LOG = logging.getLogger(__name__)
_NORMALIZE_RGB = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
)


def default_encoder_name() -> str:
    """Prefer locally cached DINOv3 ViT-Large when available, falling back to ViT-Base."""
    hub_cache = os.environ.get("HF_HUB_CACHE")
    if hub_cache:
        hub_root = Path(hub_cache)
    else:
        hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
        hub_root = hf_home / "hub"
    vitl_snapshots = hub_root / "models--facebook--dinov3-vitl16-pretrain-lvd1689m" / "snapshots"
    if vitl_snapshots.is_dir() and any(vitl_snapshots.iterdir()):
        return DEFAULT_VITL_MODEL
    return DEFAULT_VITB_MODEL


def choose_device(value: str) -> torch.device:
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(value)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Select a CPU or CUDA device")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
    return device


def image_transform(input_size: int) -> transforms.Compose:
    return transforms.Compose([SquareLetterbox(input_size), _NORMALIZE_RGB])


class ImageReadError(ValueError):
    """A file whose identity is available but whose pixels cannot be decoded."""

    def __init__(self, sha256: str, message: str) -> None:
        super().__init__(message)
        self.sha256 = sha256


def read_image[T](
    path: Path, transform: Callable[[Image.Image], T], expected_sha: str | None = None
) -> tuple[str, T]:
    """Hash and decode the same open file so prediction identifies the exact bytes read."""
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if expected_sha is not None and digest != expected_sha:
            raise ValueError(f"SHA-256 mismatch for {path}")
        handle.seek(0)
        try:
            with Image.open(handle) as image:
                if (
                    getattr(image, "n_frames", 1) != 1
                    or not 0 < image.width * image.height <= MAX_PIXELS
                ):
                    raise ValueError("Unsupported dimensions or multiple frames")
                return digest, transform(ImageOps.exif_transpose(image).convert("RGB"))
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            raise ImageReadError(digest, str(error)) from error


def _cache_file(cache_root: Path, sha256: str, input_size: int) -> Path:
    return cache_root / PREPROCESSING_VERSION / str(input_size) / sha256[:2] / f"{sha256[2:]}.webp"


def _read_cache(path: Path, input_size: int) -> Image.Image | None:
    try:
        expected = path.with_suffix(".sha256").read_text(encoding="ascii").strip()
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() == expected:
            with Image.open(BytesIO(data)) as image:
                if image.size == (input_size, input_size) and image.mode == "RGB":
                    image.load()
                    return image
    except (OSError, ValueError, Image.DecompressionBombError):
        pass
    return None


def cache_image(path: Path, sha256: str, cache_root: Path, input_size: int) -> bool:
    """Build lossless, preprocessed RGB pixels and return whether a cache entry was written."""
    destination = _cache_file(cache_root, sha256, input_size)
    if _read_cache(destination, input_size) is not None:
        return False
    _, image = read_image(path, SquareLetterbox(input_size), sha256)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staged = None
    try:
        with NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as handle:
            staged = Path(handle.name)
            buffer = BytesIO()
            image.save(buffer, "WEBP", lossless=True, method=1)
            data = buffer.getbuffer()
            handle.write(data)
        os.replace(staged, destination)
        atomic_write_text(destination.with_suffix(".sha256"), hashlib.sha256(data).hexdigest())
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
    return True


def read_training_image(
    path: Path, sha256: str, cache_root: Path, input_size: int, transform: transforms.Compose
) -> torch.Tensor:
    """Read cached pixels by original identity, verifying original bytes on a cache miss."""
    cached = _read_cache(_cache_file(cache_root, sha256, input_size), input_size)
    if cached is None:
        return read_image(path, transform, sha256)[1]
    return _NORMALIZE_RGB(cached)


def feature_dim_for_encoder(encoder: Encoder, feature_mode: str) -> int:
    """Return the feature width produced for this encoder under the requested pooling mode."""
    if feature_mode == FEATURE_MODE_V2 and getattr(encoder.model, "config", None) is not None:
        return encoder.hidden_size * 3
    return encoder.hidden_size


def feature_cache_file(
    cache_root: Path, encoder_identity: str, feature_mode: str, input_size: int, sha256: str
) -> Path:
    """Resolve the on-disk cached feature path keyed by content, encoder, mode, and size."""
    key = hashlib.sha256(f"{encoder_identity}|{feature_mode}|{input_size}".encode()).hexdigest()[:16]
    return cache_root / "features" / key / sha256[:2] / f"{sha256[2:]}.pt"


def read_cached_feature(path: Path, expected_dim: int) -> torch.Tensor | None:
    """Load one verified cached feature vector as float32, returning None on miss or mismatch."""
    if not path.is_file():
        return None
    try:
        tensor = torch.load(path, map_location="cpu", weights_only=True)
        if (
            isinstance(tensor, torch.Tensor)
            and tensor.shape == (expected_dim,)
            and torch.isfinite(tensor).all()
        ):
            return tensor.float()
    except (OSError, RuntimeError, ValueError):
        pass
    return None


def write_cached_feature(path: Path, feature: torch.Tensor) -> None:
    """Atomically store one float16 feature vector for reuse across training runs."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except PermissionError:
        if not path.parent.is_dir():
            path.parent.mkdir(parents=True, exist_ok=True)
    staged = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as handle:
            staged = Path(handle.name)
        torch.save(feature.detach().cpu().to(torch.float16).contiguous(), staged)
        os.replace(staged, path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def pool_hidden_state(
    hidden: torch.Tensor,
    model: nn.Module,
    *,
    feature_mode: str = FEATURE_MODE_V2,
) -> torch.Tensor:
    """Pool ViT token states into a float32 feature vector (differentiable for LoRA training)."""
    hidden = hidden.float()
    cls = hidden[:, 0]
    if feature_mode == FEATURE_MODE_V2:
        config = getattr(model, "config", None)
        if config is None and hasattr(model, "base_model"):
            config = getattr(model.base_model, "config", None)
        registers = int(getattr(config, "num_register_tokens", 0) or 0)
        patches = hidden[:, 1 + registers :] if hidden.ndim == 3 else hidden[:, :0]
        if patches.shape[1] > 0:
            cls_unit = F.normalize(cls, dim=-1, eps=1e-6)
            mean_unit = F.normalize(patches.mean(dim=1), dim=-1, eps=1e-6)
            max_unit = F.normalize(patches.amax(dim=1), dim=-1, eps=1e-6)
            return torch.cat((cls_unit, mean_unit, max_unit), dim=-1)
        return cls
    if feature_mode == FEATURE_MODE_V1:
        return cls
    raise ValueError(f"Unsupported feature mode: {feature_mode}")


def stack_features(
    encoder: Encoder,
    images: Sequence[torch.Tensor],
    *,
    feature_mode: str = FEATURE_MODE_V1,
) -> torch.Tensor:
    """Extract one float32 feature vector per image without retaining encoder gradients."""
    stacked = torch.stack(tuple(images))
    if encoder.device.type == "cuda":
        pixels = stacked.pin_memory().to(encoder.device, non_blocking=True)
    else:
        pixels = stacked.to(encoder.device)
    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=amp_dtype(encoder.device))
        if encoder.device.type == "cuda"
        else nullcontext()
    )
    with torch.inference_mode():
        with autocast_ctx:
            hidden = encoder.model(pixel_values=pixels).last_hidden_state
        features = pool_hidden_state(hidden, encoder.model, feature_mode=feature_mode)
    expected_width = feature_dim_for_encoder(encoder, feature_mode)
    if features.shape != (len(images), expected_width) or not torch.isfinite(features).all():
        raise ProjectError("Encoder returned an unexpected shape or non-finite features")
    return features.cpu()


_LORA_MODULE_RE = re.compile(
    r"(?:^|\.)layer\.(?P<block>\d+)\."
    r"(?:attention\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:up_proj|down_proj))$"
)


def discover_dinov3_lora_targets(backbone: nn.Module, last_n_blocks: int) -> tuple[list[int], list[str]]:
    """Find linear attention and MLP projections in the final N Transformer blocks of DINOv3."""
    depth = int(getattr(getattr(backbone, "config", None), "num_hidden_layers", 0) or 0)
    if depth <= 0 or last_n_blocks <= 0:
        return [], []
    n_blocks = min(last_n_blocks, depth)
    block_set = set(range(depth - n_blocks, depth))
    targets: list[str] = []
    for name, module in backbone.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        match = _LORA_MODULE_RE.search(name)
        if match is not None and int(match.group("block")) in block_set:
            targets.append(name)
    return sorted(block_set), sorted(targets)


def attach_lora_backbone(
    backbone: nn.Module,
    *,
    last_n_blocks: int,
    rank: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
    use_rslora: bool = True,
) -> tuple[nn.Module, dict[str, Any]]:
    """Wrap a DINOv3 backbone with PEFT LoRA on its final N blocks and return (peft_model, lora_cfg)."""
    from peft import LoraConfig, get_peft_model

    blocks, targets = discover_dinov3_lora_targets(backbone, last_n_blocks)
    if not targets:
        raise ValueError(f"Could not find DINOv3 LoRA target modules for last_n_blocks={last_n_blocks}")
    peft_cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        use_rslora=use_rslora,
        target_modules=targets,
        bias="none",
    )
    peft_model = get_peft_model(backbone, peft_cfg)
    for name, param in peft_model.named_parameters():
        param.requires_grad_("lora_" in name)
    lora_meta: dict[str, Any] = {
        "blocks": blocks,
        "rank": rank,
        "alpha": alpha,
        "dropout": dropout,
        "use_rslora": use_rslora,
        "target_modules": targets,
    }
    return peft_model, lora_meta


def extract_lora_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extract compact float16 CPU LoRA adapter weights from a PEFT-wrapped backbone."""
    return {
        name: tensor.detach().to(device="cpu", dtype=torch.float16).contiguous()
        for name, tensor in model.state_dict().items()
        if "lora_" in name
    }


def merge_lora_into_backbone(
    backbone: nn.Module,
    lora_config: Mapping[str, Any],
    lora_state: Mapping[str, torch.Tensor],
) -> nn.Module:
    """Apply saved LoRA weights and merge them into the DINOv3 linear layers for zero-overhead inference."""
    from peft import LoraConfig, get_peft_model

    peft_cfg = LoraConfig(
        r=int(lora_config["rank"]),
        lora_alpha=int(lora_config["alpha"]),
        lora_dropout=0.0,
        use_rslora=bool(lora_config.get("use_rslora", True)),
        target_modules=list(lora_config["target_modules"]),
        bias="none",
    )
    peft_model = get_peft_model(backbone, peft_cfg)
    current = peft_model.state_dict()
    missing = [name for name in lora_state if name not in current]
    if missing:
        raise ValueError(f"Saved LoRA weights do not match backbone topology: {missing[:3]}")
    cast_state = {
        name: tensor.to(device=current[name].device, dtype=current[name].dtype)
        for name, tensor in lora_state.items()
    }
    peft_model.load_state_dict(cast_state, strict=False)
    merged: nn.Module = peft_model.merge_and_unload()
    merged.requires_grad_(False).eval()
    return merged


@dataclass(frozen=True)
class Encoder:
    model: nn.Module
    device: torch.device
    revision: str | None
    identity: str
    hidden_size: int


def _local_weights_identity(model: nn.Module, configuration: str) -> str:
    # Local directories have no Hub commit guarantee. Fingerprint the actual tensor state.
    digest = hashlib.sha256(configuration.encode())
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(f"{name}:{tensor.dtype}:{tuple(tensor.shape)}\n".encode())
        array = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        digest.update(memoryview(array))
    return f"weights:{digest.hexdigest()}"


def load_encoder(
    model_name: str,
    revision: str | None,
    *,
    device: torch.device,
    local_files_only: bool,
    lora_config: Mapping[str, Any] | None = None,
    lora_state: Mapping[str, torch.Tensor] | None = None,
) -> Encoder:
    """Load a pretrained DINOv3 encoder, optionally merging saved LoRA adapters for inference."""
    from transformers import AutoModel

    mode_note = " (with merged LoRA)" if lora_state else ""
    LOG.info("Loading encoder %s%s on %s", model_name, mode_note, device)
    local_dir = Path(model_name).expanduser()
    is_local_dir = local_dir.is_dir()
    reference = str(local_dir.resolve()) if is_local_dir else model_name
    load_kwargs: dict[str, Any] = {
        "revision": revision,
        "trust_remote_code": False,
        "use_safetensors": True,
        "attn_implementation": "sdpa",
    }
    if is_local_dir or local_files_only:
        model = AutoModel.from_pretrained(reference, local_files_only=True, **load_kwargs)
    else:
        try:
            model = AutoModel.from_pretrained(reference, local_files_only=True, **load_kwargs)
        except OSError:
            LOG.info("Local cache miss for %s; downloading from Hugging Face Hub.", reference)
            model = AutoModel.from_pretrained(reference, local_files_only=False, **load_kwargs)
    if getattr(model.config, "model_type", None) != "dinov3_vit":
        raise ValueError("The baseline requires a DINOv3 ViT encoder")
    resolved = getattr(model.config, "_commit_hash", None)
    identity = (
        f"hub:{reference}@{resolved}"
        if resolved and not local_dir.is_dir()
        else _local_weights_identity(model, model.config.to_json_string(use_diff=False))
    )
    hidden_size = int(model.config.hidden_size)
    if lora_config is not None and lora_state is not None:
        model = merge_lora_into_backbone(model, lora_config, lora_state)
    else:
        model.requires_grad_(False).eval()
    model.to(device)
    return Encoder(model, device, resolved, identity, hidden_size)
