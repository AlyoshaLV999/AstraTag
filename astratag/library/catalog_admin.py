"""Snapshot export, integrity verification, and backup mixins for Library."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

from . import annotations, maintenance
from .catalog_helpers import (
    _NOT_REPLACED,
    _TRAINING_MEMBERSHIP,
    _asset,
    _character_labels,
    _ids,
    _key,
    _tag,
)
from .models import (
    MODEL_OUTPUT_SOURCE,
    OUT_OF_TAG,
    PENDING_REVIEW_GROUP,
    IntegrityReport,
    SnapshotAsset,
    Tag,
)
from .schema import SCHEMA_VERSION, connect


class _AdminCatalogMixin:
    """Training snapshot queries, catalog integrity checks, and backups."""

    def snapshot_data(
        self,
        *,
        tag_ids: Iterable[int] | None = None,
        namespace: str | None = None,
        include_excluded: bool = False,
        training_only: bool = False,
        accepted_labels: bool = False,
    ) -> tuple[list[Tag], list[SnapshotAsset]]:
        """Read the active character vocabulary and nonexcluded assets consistently."""
        _, tags, assets = self.read_snapshot_data(
            self.db_path,
            tag_ids=tag_ids,
            namespace=namespace,
            include_excluded=include_excluded,
            training_only=training_only,
            accepted_labels=accepted_labels,
        )
        return tags, assets

    @staticmethod
    def read_snapshot_data(
        db_path: Path,
        *,
        tag_ids: Iterable[int] | None = None,
        namespace: str | None = None,
        include_excluded: bool = False,
        training_only: bool = False,
        reviewed_only: bool = False,
        accepted_labels: bool = False,
        include_out_of_tag: bool = True,
    ) -> tuple[str, list[Tag], list[SnapshotAsset]]:
        """Read one catalog revision without initializing, migrating or modifying its data."""
        selected = _ids(tag_ids) if tag_ids is not None else None
        with connect(db_path, read_only=True) as connection:
            connection.execute("BEGIN")
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version != SCHEMA_VERSION:
                raise ValueError(f"Expected catalog schema {SCHEMA_VERSION}, found {version}")
            identity = connection.execute(
                "SELECT value FROM library_metadata WHERE key = 'catalog_id'"
            ).fetchone()
            if identity is None:
                raise ValueError("Library database is missing its catalog ID")
            namespace = _key(namespace) if namespace is not None else None
            tag_rows = connection.execute(
                """SELECT * FROM tags WHERE active = 1 AND kind = 'character'
                   AND (? IS NULL OR namespace = ?) ORDER BY id""",
                (namespace, namespace),
            )
            tags = [
                _tag(row)
                for row in tag_rows
                if (selected is None or row["id"] in selected)
                and not (
                    (reviewed_only or not include_out_of_tag)
                    and not row["namespace"]
                    and row["name_key"] == OUT_OF_TAG.casefold()
                )
            ]
            vocab = {tag.id for tag in tags}
            if selected is not None and selected - vocab:
                raise ValueError(
                    f"Unknown or inactive character tags in scope: {sorted(selected - vocab)}"
                )
            labels: dict[str, dict[int, str]] = defaultdict(dict)
            reviews: dict[str, set[int]] = defaultdict(set)
            out_id, character_ids = _character_labels(connection)
            confirmed_characters: set[str] = set()
            confirmed_out: set[str] = set()
            scoped_ids: dict[str, set[int]] = defaultdict(set)
            completed: dict[str, set[str]] = defaultdict(set)
            provisional: set[str] = set()
            for tag in tags:
                if tag.id != out_id:
                    scoped_ids[tag.namespace].add(tag.id)
            for row in connection.execute(
                """SELECT l.sha256, l.tag_id, l.value, l.reviewed, l.source, t.namespace
                   FROM asset_tags l JOIN tags t ON t.id = l.tag_id
                   WHERE t.active = 1 AND t.kind = 'character'
                   AND (? = 0 OR l.reviewed = 1)""", (reviewed_only,),
            ):
                sha, tag_id, value = row["sha256"], row["tag_id"], row["value"]
                if row["source"] == MODEL_OUTPUT_SOURCE:
                    provisional.add(sha)
                    continue
                if tag_id in vocab:
                    labels[sha][tag_id] = value
                    if row["reviewed"]:
                        reviews[sha].add(tag_id)
                # Older scoped reviews cover exactly the IDs explicitly judged.
                # A regular completed label set covers its represented character groups.
                if accepted_labels and value == "present" and not row["reviewed"] and tag_id != out_id:
                    completed[sha].add(row["namespace"])
                if not reviewed_only and out_id is not None and value == "present":
                    if tag_id == out_id:
                        confirmed_out.add(sha)
                    elif tag_id in character_ids:
                        confirmed_characters.add(sha)
            if out_id in vocab:
                for sha in confirmed_characters - confirmed_out:
                    labels[sha].setdefault(out_id, "absent")
            for sha in confirmed_out - confirmed_characters:
                if sha not in provisional:
                    for tag_id in character_ids & vocab:
                        labels[sha].setdefault(tag_id, "absent")
            in_scope_completed = {
                sha: namespaces
                for sha, namespaces in completed.items()
                if sha not in provisional and (namespaces & scoped_ids.keys())
            }
            vocab_character_ids = character_ids & vocab
            broad_negatives = len(in_scope_completed) >= 16
            for sha, namespaces in in_scope_completed.items():
                target_ids = (
                    vocab_character_ids
                    if broad_negatives
                    else {tag_id for ns in namespaces for tag_id in scoped_ids.get(ns, ())}
                )
                for tag_id in target_ids:
                    labels[sha].setdefault(tag_id, "absent")
            if broad_negatives:
                out_of_scope = {
                    sha
                    for sha in completed
                    if sha not in provisional and sha not in in_scope_completed
                }
                for row in connection.execute(
                    """SELECT DISTINCT l.sha256
                       FROM asset_tags l JOIN tags t ON t.id = l.tag_id
                       WHERE t.active = 1 AND t.kind = 'collection' AND t.namespace <> ?
                         AND l.value = 'present' AND l.source <> ?""",
                    (PENDING_REVIEW_GROUP, MODEL_OUTPUT_SOURCE),
                ):
                    sha = row["sha256"]
                    if (
                        sha not in provisional
                        and sha not in in_scope_completed
                        and sha not in confirmed_characters
                    ):
                        out_of_scope.add(sha)
                cross_limit = min(1024, len(in_scope_completed) * 2)
                for sha in sorted(out_of_scope)[:cross_limit]:
                    for tag_id in vocab_character_ids:
                        labels[sha].setdefault(tag_id, "absent")
            provenance: dict[str, list[str]] = defaultdict(list)
            for row in connection.execute(
                """SELECT DISTINCT sha256, original_sha256 FROM asset_sources
                   WHERE original_sha256 <> '' ORDER BY sha256, original_sha256"""
            ):
                provenance[row["sha256"]].append(row["original_sha256"])
            for row in connection.execute(
                """SELECT DISTINCT s.sha256, s.original_sha256 FROM asset_sources s
                   JOIN assets original ON original.sha256 = s.original_sha256
                   WHERE s.source_kind = 'legacy_cache'"""
            ):
                provenance[row["original_sha256"]].append(row["sha256"])
            membership = _TRAINING_MEMBERSHIP if training_only else "a.state <> 'excluded'"
            assets = [
                SnapshotAsset(
                    _asset(row),
                    labels.get(row["sha256"], {}),
                    frozenset(reviews.get(row["sha256"], ())),
                    tuple(provenance.get(row["sha256"], ())),
                )
                for row in connection.execute(
                    f"""SELECT a.* FROM assets a WHERE {_NOT_REPLACED}
                      AND (({membership}) OR (? AND a.state = 'excluded')) ORDER BY a.sha256""",
                    (include_excluded,),
                )
            ]
            return identity["value"], tags, assets

    def replay_priority_metadata(
        self, *, session_gap_seconds: float = 600.0
    ) -> tuple[frozenset[str], frozenset[str]]:
        """Read manually corrected and latest-archive-session digests for replay prioritization."""
        return self.read_replay_priority_metadata(
            self.db_path, session_gap_seconds=session_gap_seconds
        )

    @staticmethod
    def read_replay_priority_metadata(
        db_path: Path, *, session_gap_seconds: float = 600.0
    ) -> tuple[frozenset[str], frozenset[str]]:
        """Return (manually_edited_shas, latest_archive_session_shas) without taking write locks.

        ``manually_edited_shas`` includes assets with at least one non-undone post-rebuild
        ``manual`` or ``suggestion`` batch that actually changed tag presence/absence (excluding
        pure model-output confirmations or reviewed-flag-only updates).
        ``latest_archive_session_shas`` includes assets transitioned into ``archived`` state during
        the most recent contiguous archive session (within ``session_gap_seconds``).
        """
        if not math.isfinite(session_gap_seconds) or session_gap_seconds < 0:
            raise ValueError("session_gap_seconds must be a finite nonnegative number")
        with connect(db_path, read_only=True) as connection:
            connection.execute("BEGIN")
            rebuild_batch = annotations.latest_rebuild_batch(connection)
            manually_edited: set[str] = set()
            for row in connection.execute(
                """SELECT ba.sha256,
                          json_extract(ba.before_state, '$[3]') AS before_tags,
                          json_extract(ba.after_state, '$[3]') AS after_tags
                   FROM batch_assets ba
                   JOIN batches b ON b.id = ba.batch_id
                   WHERE b.id > ?
                     AND b.source IN ('manual', 'suggestion')
                     AND b.undone_at IS NULL
                     AND json_valid(ba.before_state)
                     AND json_valid(ba.after_state)
                     AND json_extract(ba.before_state, '$[3]') <> json_extract(ba.after_state, '$[3]')""",
                (rebuild_batch,),
            ):
                try:
                    before_pairs = {
                        (item[0], item[1]) for item in json.loads(row["before_tags"])
                    }
                    after_pairs = {
                        (item[0], item[1]) for item in json.loads(row["after_tags"])
                    }
                except (TypeError, ValueError, IndexError):
                    continue
                if before_pairs != after_pairs:
                    manually_edited.add(row["sha256"])

            if manually_edited:
                replacements = {
                    row["legacy_sha256"]: row["original_sha256"]
                    for row in connection.execute(
                        "SELECT legacy_sha256, original_sha256 FROM legacy_replacements"
                    )
                }
                for sha in list(manually_edited):
                    seen = {sha}
                    target = replacements.get(sha)
                    while target is not None and target not in seen:
                        manually_edited.add(target)
                        seen.add(target)
                        target = replacements.get(target)

            latest_archive: set[str] = set()
            previous_dt: datetime | None = None
            cursor = connection.execute(
                """SELECT ba.sha256, b.created_at
                   FROM batch_assets ba
                   JOIN batches b ON b.id = ba.batch_id
                   WHERE b.undone_at IS NULL
                     AND b.source IN ('dataset_archive', 'manual')
                     AND json_valid(ba.before_state)
                     AND json_valid(ba.after_state)
                     AND json_extract(ba.before_state, '$[0]') <> 'archived'
                     AND json_extract(ba.after_state, '$[0]') = 'archived'
                   ORDER BY b.created_at DESC, b.id DESC"""
            )
            for row in cursor:
                try:
                    current_dt = datetime.fromisoformat(row["created_at"])
                except (TypeError, ValueError):
                    break
                if current_dt.tzinfo is None:
                    current_dt = current_dt.replace(tzinfo=UTC)
                if (
                    previous_dt is not None
                    and abs((previous_dt - current_dt).total_seconds()) > session_gap_seconds
                ):
                    break
                latest_archive.add(row["sha256"])
                previous_dt = current_dt

            return frozenset(manually_edited), frozenset(latest_archive)

    def integrity_check(self, *, verify_hashes: bool = True) -> IntegrityReport:
        """Report missing, damaged, and unreferenced objects without changing catalog files."""
        return maintenance.integrity_check(
            self.root, self.db_path, self.staging_path, verify_hashes=verify_hashes
        )

    def backup(self, destination: Path) -> Path:
        """Create a verified, directly usable library copy in a new directory."""
        return maintenance.backup(self.root, self.db_path, destination)
