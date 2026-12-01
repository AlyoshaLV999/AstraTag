"""Priority-aware experience replay selection for already-ready multi-label tags."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Any

import torch

from .snapshot import Snapshot, SnapshotRow

__all__ = [
    "ReplayPriority",
    "build_replay_priority",
    "format_replay_priority_note",
    "ready_tag_ids_from_artifact",
    "replay_priority_summary",
    "resolve_ready_tag_ids",
    "select_replay_indices",
]


@dataclass(frozen=True)
class ReplayPriority:
    """Categorized SHA-256 priority pools for ready-tag dynamic replay.

    Priority order from highest to lowest:
    1. ``corrected_shas``: unseen since the prior model and manually edited, or existing rows
       whose labels changed relative to the prior model's snapshot.
    2. ``fresh_shas``: unseen since the prior model (newly archived/added), without manual edits.
    3. ``recent_corrected_shas``: already in the prior model, from the latest archive session
       and manually edited.
    4. ``recent_shas``: already in the prior model, from the latest archive session.
    """

    corrected_shas: frozenset[str] = frozenset()
    fresh_shas: frozenset[str] = frozenset()
    recent_corrected_shas: frozenset[str] = frozenset()
    recent_shas: frozenset[str] = frozenset()

    def is_empty(self) -> bool:
        """Return True when no priority pools contain any asset digests."""
        return not (
            self.corrected_shas
            or self.fresh_shas
            or self.recent_corrected_shas
            or self.recent_shas
        )

    def to_dict(self) -> dict[str, list[str]]:
        """Serialize to plain JSON/weights_only-safe lists for checkpoint persistence."""
        return {
            "corrected_shas": sorted(self.corrected_shas),
            "fresh_shas": sorted(self.fresh_shas),
            "recent_corrected_shas": sorted(self.recent_corrected_shas),
            "recent_shas": sorted(self.recent_shas),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any] | None) -> ReplayPriority:
        """Deserialize from checkpoint metadata, tolerating missing or legacy entries."""
        if not isinstance(payload, Mapping):
            return cls()
        return cls(
            corrected_shas=frozenset(payload.get("corrected_shas") or ()),
            fresh_shas=frozenset(payload.get("fresh_shas") or ()),
            recent_corrected_shas=frozenset(payload.get("recent_corrected_shas") or ()),
            recent_shas=frozenset(payload.get("recent_shas") or ()),
        )


def ready_tag_ids_from_artifact(initial: Mapping[str, Any] | None) -> set[int]:
    """Return tag IDs that already achieved 'ready' calibration status in an initial artifact."""
    if not initial:
        return set()
    thresholds = initial.get("thresholds")
    if not isinstance(thresholds, Mapping):
        return set()
    return {
        int(tag_id)
        for tag_id, entry in thresholds.items()
        if isinstance(entry, Mapping) and entry.get("status") == "ready"
    }


def resolve_ready_tag_ids(
    initial: Mapping[str, Any] | None,
    checkpoint: Mapping[str, Any] | None,
    *,
    ready_replay_ratio: float,
) -> set[int]:
    """Resolve active ready tag IDs from a resumed checkpoint or initial artifact."""
    if ready_replay_ratio >= 1.0:
        return set()
    if checkpoint is not None and "ready_tag_ids" in checkpoint:
        saved = checkpoint.get("ready_tag_ids")
        if isinstance(saved, Sequence) and not isinstance(saved, (str, bytes)):
            return {int(tag_id) for tag_id in saved}
    return ready_tag_ids_from_artifact(initial)


def build_replay_priority(
    rows: Sequence[SnapshotRow],
    prior_snapshot: Snapshot | None,
    *,
    current_tag_ids: AbstractSet[int] | None = None,
    manually_edited_shas: AbstractSet[str] = frozenset(),
    recent_archive_shas: AbstractSet[str] = frozenset(),
) -> ReplayPriority:
    """Classify training rows into replay priority tiers relative to the prior model.

    :param rows: Training split rows in the current snapshot.
    :param prior_snapshot: Snapshot used to train the base model, if available.
    :param current_tag_ids: Active vocabulary IDs in the current snapshot (used to compare
        label changes only on the intersection with ``prior_snapshot`` so vocabulary additions
        or deletions do not falsely mark unchanged rows as edited).
    :param manually_edited_shas: Digests with non-undone manual label edits in catalog history.
    :param recent_archive_shas: Digests archived during the most recent archive session.
    :return: Disjoint priority tiers for :func:`select_replay_indices`.
    """
    if prior_snapshot is None and not manually_edited_shas and not recent_archive_shas:
        return ReplayPriority()

    prior_train: dict[str, SnapshotRow] | None = None
    common_tag_ids: set[int] = set()
    if prior_snapshot is not None:
        prior_train = {row.sha256: row for row in prior_snapshot.rows if row.split == "train"}
        prior_tag_ids = {tag.id for tag in prior_snapshot.tags}
        if current_tag_ids is None:
            common_tag_ids = prior_tag_ids
        else:
            common_tag_ids = prior_tag_ids & set(current_tag_ids)

    corrected: set[str] = set()
    fresh: set[str] = set()
    recent_corrected: set[str] = set()
    recent: set[str] = set()

    for row in rows:
        if row.split != "train":
            continue
        sha = row.sha256
        is_edited = sha in manually_edited_shas
        is_recent = sha in recent_archive_shas
        if prior_train is not None:
            prev = prior_train.get(sha)
            if prev is None:
                if is_edited:
                    corrected.add(sha)
                else:
                    fresh.add(sha)
                continue
            cur_pos = tuple(tag_id for tag_id in row.positive_tag_ids if tag_id in common_tag_ids)
            prev_pos = tuple(tag_id for tag_id in prev.positive_tag_ids if tag_id in common_tag_ids)
            cur_scope = tuple(tag_id for tag_id in row.reviewed_scope if tag_id in common_tag_ids)
            prev_scope = tuple(tag_id for tag_id in prev.reviewed_scope if tag_id in common_tag_ids)
            label_changed = cur_pos != prev_pos or cur_scope != prev_scope
            if not label_changed and is_edited:
                cur_neg = tuple(
                    tag_id for tag_id in row.negative_tag_ids if tag_id in common_tag_ids
                )
                prev_neg = tuple(
                    tag_id for tag_id in prev.negative_tag_ids if tag_id in common_tag_ids
                )
                label_changed = cur_neg != prev_neg
            if label_changed:
                corrected.add(sha)
                continue
            if is_recent:
                if is_edited:
                    recent_corrected.add(sha)
                else:
                    recent.add(sha)
        elif is_recent:
            if is_edited:
                corrected.add(sha)
            else:
                fresh.add(sha)

    return ReplayPriority(
        corrected_shas=frozenset(corrected),
        fresh_shas=frozenset(fresh),
        recent_corrected_shas=frozenset(recent_corrected),
        recent_shas=frozenset(recent),
    )


def _sample_from_pool(pool: Sequence[int], limit: int, rng: torch.Generator) -> list[int]:
    if limit <= 0 or not pool:
        return []
    if len(pool) <= limit:
        return list(pool)
    perm = torch.randperm(len(pool), generator=rng)[:limit].tolist()
    return [pool[i] for i in perm]


def _select_prioritized_subset(
    rows: Sequence[SnapshotRow],
    candidates: Sequence[int],
    k: int,
    priority: ReplayPriority | None,
    rng: torch.Generator,
) -> list[int]:
    """Select ``k`` indices from ``candidates``, prioritizing fresh/corrected rows while preserving old anchors."""
    n = len(candidates)
    if k <= 0 or n == 0:
        return []
    if k >= n:
        return list(candidates)
    if priority is None or priority.is_empty():
        return _sample_from_pool(candidates, k, rng)

    corrected: list[int] = []
    fresh: list[int] = []
    recent_corrected: list[int] = []
    recent: list[int] = []
    baseline: list[int] = []
    for idx in candidates:
        sha = rows[idx].sha256
        if sha in priority.corrected_shas:
            corrected.append(idx)
        elif sha in priority.fresh_shas:
            fresh.append(idx)
        elif sha in priority.recent_corrected_shas:
            recent_corrected.append(idx)
        elif sha in priority.recent_shas:
            recent.append(idx)
        else:
            baseline.append(idx)

    # Reserve up to 25% of slots for already-seen anchors when available so LoRA does not drift
    # onto a narrow newly archived batch and forget historical styles.
    old_pool_count = len(recent_corrected) + len(recent) + len(baseline)
    anchor_reserve = min(old_pool_count, k // 4)
    delta_budget = k - anchor_reserve

    picked = _sample_from_pool(corrected, delta_budget, rng)
    picked.extend(_sample_from_pool(fresh, delta_budget - len(picked), rng))

    remaining = k - len(picked)
    if remaining <= 0:
        return picked

    # Cap already-seen latest-archive boost at 25% of remaining slots unless baseline is smaller.
    recent_budget = max(remaining - len(baseline), remaining // 4)
    picked_recent = _sample_from_pool(recent_corrected, recent_budget, rng)
    picked_recent.extend(_sample_from_pool(recent, recent_budget - len(picked_recent), rng))
    picked.extend(picked_recent)

    baseline_need = k - len(picked)
    if baseline_need > 0:
        picked.extend(_sample_from_pool(baseline, baseline_need, rng))
    return picked


def select_replay_indices(
    rows: Sequence[SnapshotRow],
    ready_tag_ids: set[int],
    *,
    ratio: float,
    min_per_tag: int,
    max_per_tag: int,
    rng: torch.Generator,
    priority: ReplayPriority | None = None,
) -> list[int]:
    """Keep 100% of unready-tag rows and dynamically subsample ready-tag and negative anchors.

    When ``priority`` is provided, newly archived and manually corrected images fill ready-tag
    (and capped negative) replay slots first while still reserving anchor slots from the older
    pool to prevent catastrophic forgetting.
    """
    if ratio >= 1.0 or not ready_tag_ids:
        return list(range(len(rows)))
    unready: set[int] = set()
    negatives: list[int] = []
    ready_only_by_tag: dict[int, list[int]] = {}
    for idx, row in enumerate(rows):
        pos = row.positive_tag_ids
        if not pos:
            negatives.append(idx)
            continue
        if any(tag_id not in ready_tag_ids for tag_id in pos):
            unready.add(idx)
            continue
        for tag_id in pos:
            ready_only_by_tag.setdefault(tag_id, []).append(idx)

    selected: set[int] = set(unready)
    if ratio > 0.0:
        for tag_id in sorted(ready_only_by_tag):
            candidates = ready_only_by_tag[tag_id]
            n = len(candidates)
            target = round(n * ratio)
            if min_per_tag > 0:
                target = max(target, min_per_tag)
            if max_per_tag > 0:
                target = min(target, max_per_tag)
            k = min(n, max(0, target))
            if k <= 0:
                continue
            if k >= n:
                selected.update(candidates)
            else:
                selected.update(_select_prioritized_subset(rows, candidates, k, priority, rng))

    if negatives:
        neg_cap = max(len(unready), min(len(negatives), 512))
        if len(negatives) <= neg_cap:
            selected.update(negatives)
        else:
            selected.update(_select_prioritized_subset(rows, negatives, neg_cap, priority, rng))

    if not selected:
        return list(range(len(rows)))
    return sorted(selected)


def replay_priority_summary(
    rows: Sequence[SnapshotRow],
    ready_tag_ids: set[int],
    priority: ReplayPriority | None,
    *,
    ratio: float | None = None,
) -> tuple[int, int, int]:
    """Count replay-eligible rows in (delta_corrected, delta_fresh, recent_only).

    When ``ratio`` is ``0.0``, ready-only positive rows are skipped by
    :func:`select_replay_indices`, so only capped negative rows are counted.
    """
    if priority is None or priority.is_empty() or not ready_tag_ids:
        return 0, 0, 0
    if ratio is not None and ratio >= 1.0:
        return 0, 0, 0
    include_ready = ratio is None or ratio > 0.0
    unready_count = 0
    negatives: list[SnapshotRow] = []
    ready_rows: list[SnapshotRow] = []
    for row in rows:
        pos = row.positive_tag_ids
        if not pos:
            negatives.append(row)
        elif any(tag_id not in ready_tag_ids for tag_id in pos):
            unready_count += 1
        elif include_ready:
            ready_rows.append(row)
    eligible: list[SnapshotRow] = list(ready_rows)
    if negatives:
        neg_cap = max(unready_count, min(len(negatives), 512))
        if include_ready or len(negatives) > neg_cap:
            eligible.extend(negatives)
    delta_corrected = 0
    delta_fresh = 0
    recent_only = 0
    for row in eligible:
        sha = row.sha256
        if sha in priority.corrected_shas:
            delta_corrected += 1
        elif sha in priority.fresh_shas:
            delta_fresh += 1
        elif sha in priority.recent_corrected_shas or sha in priority.recent_shas:
            recent_only += 1
    return delta_corrected, delta_fresh, recent_only


def format_replay_priority_note(
    rows: Sequence[SnapshotRow],
    ready_tag_ids: set[int],
    priority: ReplayPriority | None,
    *,
    ratio: float | None = None,
) -> str:
    """Build a concise Chinese log fragment summarizing active replay priority pools."""
    delta_corrected, delta_fresh, recent_only = replay_priority_summary(
        rows, ready_tag_ids, priority, ratio=ratio
    )
    delta_total = delta_corrected + delta_fresh
    if delta_total > 0:
        if delta_corrected > 0:
            return f" | 优先纳入新增/修正图 {delta_total} 张（含人工修正 {delta_corrected} 张）"
        return f" | 优先纳入新增归档图 {delta_total} 张"
    if recent_only > 0:
        return f" | 优先倾斜最近归档 {recent_only} 张"
    return ""
