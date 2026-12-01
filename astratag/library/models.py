"""Values shared by catalog clients without loading model dependencies."""

from __future__ import annotations

from dataclasses import dataclass

from ..core.image_files import ALLOWED_SUFFIXES

ASSET_STATES = ("unlabeled", "review", "archived", "excluded")
RATINGS = ("unknown", "sfw", "nsfw")
DEFAULT_RATING = "sfw"
TAG_KINDS = ("character", "work", "collection")
SUGGESTION_STATUSES = ("ready", "empty", "review", "error")
SUPPORTED_IMAGE_SUFFIXES = ALLOWED_SUFFIXES
OUT_OF_TAG = "OUTOFTAG"
PENDING_REVIEW_GROUP = "待打标"
MODEL_OUTPUT_SOURCE = "model_output"
DELETED_TAG_NAMESPACE_PREFIX = ":deleted:"


@dataclass(frozen=True, slots=True)
class Asset:
    """Managed image bytes and their current catalog metadata."""

    sha256: str
    size_bytes: int
    state: str
    rating: str
    group_id: str | None
    relative_path: str
    revision: int


@dataclass(frozen=True, slots=True)
class AssetSource:
    """An observed import location with optional legacy source identity."""

    id: int
    sha256: str
    source_kind: str
    path: str
    provenance: str
    original_sha256: str | None
    imported_at: str


@dataclass(frozen=True, slots=True)
class Tag:
    """A stable catalog label with a scope and editable display name."""

    id: int
    kind: str
    namespace: str
    name: str
    active: bool


@dataclass(frozen=True, slots=True)
class ImportResult:
    """The resolved catalog asset and whether its row was created."""

    asset: Asset
    created: bool


@dataclass(frozen=True, slots=True)
class SnapshotAsset:
    """Training-facing metadata read in one catalog transaction."""

    asset: Asset
    annotations: dict[int, str]
    reviewed_scope: frozenset[int]
    original_sha256s: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Suggestion:
    """One model's proposal for adding a tag to an image."""

    id: int
    tag_id: int
    score: float
    decision: str


@dataclass(frozen=True, slots=True)
class SuggestionRun:
    """Versioned prediction status and any proposed tags."""

    id: int
    model_version: str
    threshold_version: str
    status: str
    error: str
    suggestions: tuple[Suggestion, ...]


@dataclass(frozen=True, slots=True)
class IntegrityReport:
    """Persistent object errors and unreferenced files to reconcile."""

    missing: tuple[str, ...]
    corrupt: tuple[str, ...]
    orphaned: tuple[str, ...]
    staged: tuple[str, ...]
    database_errors: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """Return whether all recorded objects and database relations are intact."""
        return not (self.missing or self.corrupt or self.database_errors)
