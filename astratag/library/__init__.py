"""Project-local image catalog with versioned metadata and content identity."""

from .catalog import Library
from .deletion import (
    RestoreDeletionsResult,
    TrashAssetsResult,
    TrashedFileRecord,
    recycle_bin_available,
)
from .models import (
    ASSET_STATES,
    RATINGS,
    SUPPORTED_IMAGE_SUFFIXES,
    TAG_KINDS,
    Asset,
    AssetSource,
    ImportResult,
    IntegrityReport,
    SnapshotAsset,
    Suggestion,
    SuggestionRun,
    Tag,
)
from .out_of_tag import (
    OutOfTagCompactResult,
    OutOfTagImportResult,
    compact_out_of_tag_library,
    import_file_to_out_of_tag,
)

__all__ = [
    "ASSET_STATES",
    "RATINGS",
    "SUPPORTED_IMAGE_SUFFIXES",
    "TAG_KINDS",
    "Asset",
    "AssetSource",
    "ImportResult",
    "IntegrityReport",
    "Library",
    "OutOfTagCompactResult",
    "OutOfTagImportResult",
    "RestoreDeletionsResult",
    "SnapshotAsset",
    "Suggestion",
    "SuggestionRun",
    "Tag",
    "TrashAssetsResult",
    "TrashedFileRecord",
    "compact_out_of_tag_library",
    "import_file_to_out_of_tag",
    "recycle_bin_available",
]
