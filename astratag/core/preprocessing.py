"""Shared image preprocessing constants and aspect-preserving transforms."""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

from .common import IMAGENET_MEAN

MAX_PIXELS = 250_000_000
register_heif_opener()


@dataclass(frozen=True)
class SquareLetterbox:
    """Resize without distortion or cropping and pad to a square in RGB space."""

    size: int

    def __call__(self, image: Image.Image) -> Image.Image:
        return ImageOps.pad(
            image,
            (self.size, self.size),
            method=Image.Resampling.BILINEAR,
            color=tuple(round(value * 255) for value in IMAGENET_MEAN),
        )
