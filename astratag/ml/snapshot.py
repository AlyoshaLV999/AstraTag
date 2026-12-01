"""Freeze catalog annotations and work-group assignments for reproducible training."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from functools import cached_property
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING
from uuid import UUID

if TYPE_CHECKING:
    from ..library import SnapshotAsset, Tag

SPLITS = ("train", "val", "calibration", "test")
DEFAULT_FRACTIONS = dict(zip(SPLITS, (0.6, 0.2, 0.1, 0.1), strict=True))
QUARANTINE = "quarantine"
ASSIGNMENT_POLICY = "group-hash-and-support-v1"
SHA256 = re.compile(r"[0-9a-f]{64}\Z")


@dataclass(frozen=True)
class SnapshotTag:
    id: int
    kind: str
    namespace: str
    name: str


@dataclass(frozen=True)
class SnapshotRow:
    sha256: str
    relative_path: str
    group_id: str
    split: str
    positive_tag_ids: tuple[int, ...]
    negative_tag_ids: tuple[int, ...]
    reviewed_scope: tuple[int, ...]
    prior_splits: tuple[str, ...] = ()
    original_sha256s: tuple[str, ...] = ()


@dataclass(frozen=True)
class Snapshot:
    tags: tuple[SnapshotTag, ...]
    rows: tuple[SnapshotRow, ...]
    seed: int
    fractions: tuple[float, ...]
    catalog_id: str | None = None
    retained_splits: tuple[tuple[str, tuple[str, ...]], ...] = ()
    evidence_policy: str | None = None

    @property
    def reviewed_only(self) -> bool:
        """Identify historical snapshots restricted to explicit scoped review."""
        return self.evidence_policy == "reviewed_only"

    def payload(self) -> dict[str, object]:
        """Return the rows, ordered vocabulary and policy covered by the snapshot hash."""
        payload = {
            "version": 1,
            "seed": self.seed,
            "catalog_id": self.catalog_id,
            "assignment": ASSIGNMENT_POLICY,
            "fractions": dict(zip(SPLITS, self.fractions, strict=True)),
            "tags": [asdict(tag) for tag in self.tags],
            "rows": [asdict(row) for row in self.rows],
        }
        if self.retained_splits:
            payload["retained_splits"] = dict(self.retained_splits)
        if self.evidence_policy is not None:
            payload["evidence_policy"] = self.evidence_policy
        return payload

    @cached_property
    def sha256(self) -> str:
        """Identity of canonical content, independent of where the file lives."""
        return hashlib.sha256(_canonical(self.payload()).encode("utf-8")).hexdigest()

    def stats(self, splits: Iterable[str] = (*SPLITS, QUARANTINE)) -> dict[str, dict[str, object]]:
        """Count distinct assets, groups and label support for the requested splits."""
        results: dict[str, dict[str, object]] = {}
        for split in splits:
            rows = [row for row in self.rows if row.split == split]
            positives = Counter(tag for row in rows for tag in row.positive_tag_ids)
            negatives = Counter(tag for row in rows for tag in row.negative_tag_ids)
            positive_groups: dict[int, set[str]] = defaultdict(set)
            negative_groups: dict[int, set[str]] = defaultdict(set)
            for row in rows:
                for tag in row.positive_tag_ids:
                    positive_groups[tag].add(row.group_id)
                for tag in row.negative_tag_ids:
                    negative_groups[tag].add(row.group_id)
            results[split] = {
                "images": len(rows),
                "reviewed_images": sum(
                    bool(row.positive_tag_ids or row.negative_tag_ids) for row in rows
                ),
                "groups": len({row.group_id for row in rows}),
                "tags": {
                    str(tag.id): {
                        "positive": positives[tag.id],
                        "negative": negatives[tag.id],
                        "unknown": len(rows) - positives[tag.id] - negatives[tag.id],
                        "positive_groups": len(positive_groups[tag.id]),
                        "negative_groups": len(negative_groups[tag.id]),
                    }
                    for tag in self.tags
                },
            }
        return results


def _canonical(value: object) -> str:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def _validated_fractions(fractions: Mapping[str, float] | None) -> tuple[float, ...]:
    values = DEFAULT_FRACTIONS if fractions is None else fractions
    if set(values) != set(SPLITS):
        raise ValueError(f"Split fractions must specify {', '.join(SPLITS)}")
    if any(type(value) not in (int, float) or not 0 <= value <= 1 for value in values.values()):
        raise ValueError("Split fractions must be finite numbers in [0, 1]")
    if values["train"] == 0 or not math.isclose(sum(values.values()), 1):
        raise ValueError("Split fractions must sum to one and include training")
    return tuple(float(values[split]) for split in SPLITS)


def _prior_splits(value: str | Iterable[str]) -> tuple[str, ...]:
    splits = {value} if isinstance(value, str) else set(value)
    if not splits.issubset((*SPLITS, QUARANTINE)):
        raise ValueError(f"Invalid historical split names: {sorted(splits)}")
    return tuple(split for split in (*SPLITS, QUARANTINE) if split in splits)


def _group_split(group_id: str, seed: int, fractions: tuple[float, ...]) -> str:
    # A new group leaves existing assignments unchanged even as the catalog grows.
    digest = hashlib.sha256(f"{seed}:{group_id}".encode()).digest()
    position = (int.from_bytes(digest[:8], "big") >> 11) / (1 << 53)
    boundary = 0.0
    for split, fraction in zip(SPLITS, fractions, strict=True):
        boundary += fraction
        if position < boundary:
            return split
    return next(split for split, fraction in reversed(tuple(zip(SPLITS, fractions))) if fraction)


def _fixed_split(prior: set[str]) -> str | None:
    if QUARANTINE in prior or len(prior) > 1:
        return QUARANTINE
    return next(iter(prior), None)


def _balance_support(
    rows: list[SnapshotRow],
    assignments: dict[str, str],
    locked: set[str],
    fractions: tuple[float, ...],
) -> None:
    """Repair uncovered tag polarities with whole groups, prioritizing earlier splits."""
    evidence: dict[str, set[tuple[int, bool]]] = defaultdict(set)
    group_sizes = Counter(row.group_id for row in rows)
    for row in rows:
        if row.split != QUARANTINE:
            evidence[row.group_id].update((tag, True) for tag in row.positive_tag_ids)
            evidence[row.group_id].update((tag, False) for tag in row.negative_tag_ids)

    support: dict[str, Counter[tuple[int, bool]]] = {split: Counter() for split in SPLITS}
    available: dict[tuple[int, bool], list[str]] = defaultdict(list)
    image_counts: Counter[str] = Counter()
    total = 0
    for group, facts in evidence.items():
        split = assignments[group]
        image_counts[split] += group_sizes[group]
        total += group_sizes[group]
        support[split].update(facts)
        if group not in locked:
            for fact in facts:
                available[fact].append(group)

    priority = {split: rank for rank, split in enumerate(SPLITS)}
    target_sizes = {
        split: total * fraction for split, fraction in zip(SPLITS, fractions, strict=True)
    }
    rare_first = sorted(available, key=lambda fact: (len(available[fact]), fact))
    for target in SPLITS:
        if not target_sizes[target]:
            continue
        for fact in rare_first:
            if support[target][fact]:
                continue
            candidate: tuple[int, float, str] | None = None
            for group in available[fact]:
                donor = assignments[group]
                if donor == target:
                    continue
                lost = sum(support[donor][other] == 1 for other in evidence[group])
                if lost and priority[donor] <= priority[target]:
                    continue
                size = group_sizes[group]
                donor_gap = image_counts[donor] - target_sizes[donor]
                target_gap = image_counts[target] - target_sizes[target]
                drift = (
                    abs(donor_gap - size)
                    + abs(target_gap + size)
                    - abs(donor_gap)
                    - abs(target_gap)
                )
                option = (lost, drift, group)
                if candidate is None or option < candidate:
                    candidate = option
            if candidate is not None:
                group = candidate[2]
                donor = assignments[group]
                assignments[group] = target
                support[donor].subtract(evidence[group])
                support[target].update(evidence[group])
                image_counts[donor] -= group_sizes[group]
                image_counts[target] += group_sizes[group]


def _work_groups(candidates: list[SnapshotAsset]) -> dict[str, str]:
    parents: dict[str, str] = {}

    def root(node: str) -> str:
        parents.setdefault(node, node)
        while parents[node] != node:
            parents[node] = parents[parents[node]]
            node = parents[node]
        return node

    for row in candidates:
        node = f"asset:{row.asset.sha256}"
        links = [f"asset:{digest}" for digest in row.original_sha256s]
        if row.asset.group_id:
            links.append(f"group:{row.asset.group_id}")
        for link in links:
            first, second = sorted(
                (root(node), root(link)), key=lambda value: (not value.startswith("group:"), value)
            )
            parents[second] = first
    return {row.asset.sha256: root(f"asset:{row.asset.sha256}") for row in candidates}


def build_snapshot(
    rows: Iterable[SnapshotAsset],
    tags: Iterable[Tag | SnapshotTag],
    *,
    legacy_split_by_sha: Mapping[str, str | Iterable[str]] | None = None,
    seed: int = 3407,
    fractions: Mapping[str, float] | None = None,
    catalog_id: str | None = None,
    previous: Snapshot | Iterable[Snapshot] | None = None,
    reviewed_only: bool = False,
    accepted_labels: bool = False,
) -> Snapshot:
    """Assign entire work groups, honoring prior exposure and quarantining conflicting roles."""
    split_fractions = _validated_fractions(fractions)
    vocabulary = tuple(
        SnapshotTag(tag.id, tag.kind, tag.namespace, tag.name)
        for tag in sorted(tags, key=lambda tag: tag.id)
    )
    active_tag_ids = {tag.id for tag in vocabulary}
    priors = legacy_split_by_sha or {}
    inherited: dict[str, set[str]] = defaultdict(set)
    previous_snapshots = (previous,) if isinstance(previous, Snapshot) else previous or ()
    for prior_snapshot in previous_snapshots:
        if prior_snapshot.catalog_id != catalog_id:
            raise ValueError("Previous split history belongs to another catalog")
        for identity, splits in prior_snapshot.retained_splits:
            inherited[identity].update(splits)
        for row in prior_snapshot.rows:
            for identity in _split_identities(row.sha256, row.original_sha256s, row.group_id):
                inherited[identity].add(row.split)
    membership = sorted(rows, key=lambda row: row.asset.sha256)
    group_by_digest = _work_groups(membership)
    group_history: dict[str, set[str]] = defaultdict(set)
    excluded_history: dict[str, set[str]] = defaultdict(set)
    history_by_digest: dict[str, tuple[str, ...]] = {}
    for row in membership:
        digest = row.asset.sha256
        group_id = group_by_digest[digest]
        identities = _split_identities(digest, row.original_sha256s, group_id)
        if row.asset.group_id:
            identities = (*identities, f"group:{row.asset.group_id}")
        prior = _prior_splits(
            split
            for key in identities
            for split in (*_prior_splits(priors.get(key, ())), *inherited.get(key, ()))
        )
        history_by_digest[digest] = prior
        group_history[group_id].update(prior)
        if row.asset.state == "excluded":
            excluded_history[group_id].update(prior)

    fixed = {group_id: _fixed_split(prior) for group_id, prior in group_history.items()}
    group_splits = {
        group_id: split or _group_split(group_id, seed, split_fractions)
        for group_id, split in fixed.items()
    }
    entries: list[SnapshotRow] = []
    for candidate in membership:
        asset = candidate.asset
        if asset.state == "excluded":
            continue
        group_id = group_by_digest[asset.sha256]
        annotations = active_tag_ids.intersection(candidate.annotations)
        if reviewed_only:
            annotations.intersection_update(candidate.reviewed_scope)
        entries.append(
            SnapshotRow(
                sha256=asset.sha256,
                relative_path=asset.relative_path,
                group_id=group_id,
                split=group_splits[group_id],
                positive_tag_ids=tuple(
                    sorted(tag for tag in annotations if candidate.annotations[tag] == "present")
                ),
                negative_tag_ids=tuple(
                    sorted(tag for tag in annotations if candidate.annotations[tag] == "absent")
                ),
                reviewed_scope=tuple(sorted(active_tag_ids.intersection(candidate.reviewed_scope))),
                prior_splits=_prior_splits(
                    (*history_by_digest[asset.sha256], *excluded_history[group_id])
                ),
                original_sha256s=tuple(sorted(set(candidate.original_sha256s))),
            )
        )
    _balance_support(
        entries,
        group_splits,
        {group for group in fixed if fixed[group] is not None},
        split_fractions,
    )
    assignments = tuple(replace(row, split=group_splits[row.group_id]) for row in entries)
    # Keep prior assignments for identities currently absent, excluded or replaced.
    for row in assignments:
        for identity in _split_identities(row.sha256, row.original_sha256s, row.group_id):
            inherited.pop(identity, None)
    retained = tuple((key, _prior_splits(value)) for key, value in sorted(inherited.items()))
    if accepted_labels and reviewed_only:
        raise ValueError("Select one snapshot evidence policy")
    policy = "reviewed_only" if reviewed_only else "accepted_labels" if accepted_labels else None
    snapshot = Snapshot(vocabulary, assignments, seed, split_fractions, catalog_id, retained, policy)
    _validate_snapshot(snapshot)
    return snapshot


def _split_identities(sha: str, originals: tuple[str, ...], group_id: str) -> tuple[str, ...]:
    return (sha, *originals, group_id) if group_id.startswith("group:") else (sha, *originals)


def _valid_relative_path(value: str) -> bool:
    path = PurePosixPath(value)
    return (
        bool(path.parts)
        and path.as_posix() == value
        and not path.is_absolute()
        and not any(part in {".", ".."} for part in path.parts)
        and not any(character in value for character in ("\\", ":", "\x00"))
        and not PureWindowsPath(value).drive
    )


def _validate_snapshot(snapshot: Snapshot) -> None:
    if type(snapshot.seed) is not int:
        raise ValueError("Snapshot seed must be an integer")
    if snapshot.catalog_id is not None and not isinstance(snapshot.catalog_id, str):
        raise ValueError("Snapshot catalog identity must be a UUID string")
    if snapshot.catalog_id is not None:
        UUID(snapshot.catalog_id)
    for identity, splits in snapshot.retained_splits:
        if not (SHA256.fullmatch(identity) or (identity.startswith("group:") and identity[6:])):
            raise ValueError("Invalid retained split identity")
        if not splits or splits != _prior_splits(splits):
            raise ValueError("Retained splits must be nonempty, unique and ordered")
    ids = tuple(tag.id for tag in snapshot.tags)
    if not ids or any(type(tag_id) is not int or tag_id < 1 for tag_id in ids):
        raise ValueError("Snapshot requires positive integer tag IDs")
    if tuple(sorted(set(ids))) != ids:
        raise ValueError("Snapshot tag IDs must be unique and ordered")
    if any(
        not all(isinstance(text, str) for text in (tag.kind, tag.namespace, tag.name))
        or not tag.name
        for tag in snapshot.tags
    ):
        raise ValueError("Snapshot tag descriptions must be strings with a name")
    active = set(ids)
    digests = tuple(row.sha256 for row in snapshot.rows)
    if any(not isinstance(digest, str) or not SHA256.fullmatch(digest) for digest in digests):
        raise ValueError("Snapshot asset SHA-256 is invalid")
    if tuple(sorted(set(digests))) != digests:
        raise ValueError("Snapshot asset SHA-256 values must be unique and ordered")
    group_splits: dict[str, str] = {}
    linked_groups: dict[str, str] = {}
    history: dict[str, set[str]] = defaultdict(set)
    for row in snapshot.rows:
        if not _valid_relative_path(row.relative_path) or not row.group_id:
            raise ValueError("Snapshot row path or group is invalid")
        if row.split not in (*SPLITS, QUARANTINE):
            raise ValueError("Snapshot row split is invalid")
        if group_splits.setdefault(row.group_id, row.split) != row.split:
            raise ValueError(f"Work group crosses snapshot splits: {row.group_id}")
        for digest in (row.sha256, *row.original_sha256s):
            if not isinstance(digest, str) or not SHA256.fullmatch(digest):
                raise ValueError("Snapshot provenance SHA-256 is invalid")
            if linked_groups.setdefault(digest, row.group_id) != row.group_id:
                raise ValueError(f"Linked source crosses work groups: {digest}")
        if row.prior_splits != _prior_splits(row.prior_splits):
            raise ValueError("Snapshot historical splits must be unique and ordered")
        history[row.group_id].update(row.prior_splits)
        for field in (row.positive_tag_ids, row.negative_tag_ids, row.reviewed_scope):
            if (
                any(type(tag) is not int for tag in field)
                or tuple(sorted(set(field))) != field
                or not set(field).issubset(active)
            ):
                raise ValueError(
                    "Snapshot annotation IDs must be unique, ordered vocabulary members"
                )
        if set(row.positive_tag_ids).intersection(row.negative_tag_ids):
            raise ValueError("Snapshot contains conflicting known labels")
        if snapshot.reviewed_only and not set(row.positive_tag_ids + row.negative_tag_ids).issubset(
            row.reviewed_scope
        ):
            raise ValueError("Reviewed-only snapshot contains an unreviewed label")
    for group_id, split in group_splits.items():
        expected = _fixed_split(history[group_id])
        if (expected is not None and split != expected) or (
            expected is None
            and (split not in SPLITS or not snapshot.fractions[SPLITS.index(split)])
        ):
            raise ValueError(f"Snapshot split contradicts assignment policy: {group_id}")


def write_snapshot(snapshot: Snapshot, path: Path) -> None:
    """Write a durable manifest and refuse to replace an existing differing revision."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = _canonical({**snapshot.payload(), "sha256": snapshot.sha256}) + "\n"
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        staged = Path(handle.name)
        try:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        except OSError:
            handle.close()
            staged.unlink(missing_ok=True)
            raise
    try:
        if os.name == "nt":
            staged.rename(path)
        else:
            os.link(staged, path)
    except FileExistsError:
        if load_snapshot(path).sha256 != snapshot.sha256:
            raise ValueError(f"Snapshot path already contains another revision: {path}") from None
    finally:
        staged.unlink(missing_ok=True)


def load_snapshot(path: Path) -> Snapshot:
    """Validate serialized structure, group assignments and content hash."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["version"] != 1 or payload["assignment"] != ASSIGNMENT_POLICY:
            raise ValueError("Unsupported snapshot version")
        if "evidence_policy" in payload and payload["evidence_policy"] not in (
            "reviewed_only", "accepted_labels"
        ):
            raise ValueError("Unsupported snapshot evidence policy")
        tags = tuple(SnapshotTag(**tag) for tag in payload["tags"])
        rows = []
        for row in payload["rows"]:
            for key in (
                "positive_tag_ids",
                "negative_tag_ids",
                "reviewed_scope",
                "prior_splits",
                "original_sha256s",
            ):
                row[key] = tuple(row[key])
            rows.append(SnapshotRow(**row))
        snapshot = Snapshot(
            tags,
            tuple(rows),
            payload["seed"],
            _validated_fractions(payload["fractions"]),
            payload.get("catalog_id"),
            tuple(
                (key, tuple(splits))
                for key, splits in sorted(payload.get("retained_splits", {}).items())
            ),
            payload.get("evidence_policy"),
        )
        _validate_snapshot(snapshot)
        if snapshot.sha256 != payload["sha256"]:
            raise ValueError("Snapshot SHA-256 does not match its content")
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid snapshot {path}: {error}") from error
    return snapshot
