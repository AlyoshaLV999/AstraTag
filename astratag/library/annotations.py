"""Known label updates, scoped review, and reversible catalog history."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime

from .models import DELETED_TAG_NAMESPACE_PREFIX, MODEL_OUTPUT_SOURCE, OUT_OF_TAG

NON_REVERSIBLE_BATCH_SOURCES = frozenset(
    {"tag_merge", "asset_delete", "asset_restore", "dataset_archive", "outoftag_compact"}
)


@dataclass(frozen=True, slots=True)
class Annotation:
    value: str
    source: str
    reviewed: bool


@dataclass(frozen=True, slots=True)
class AssetState:
    state: str
    rating: str
    group_id: str | None
    annotations: dict[int, Annotation]


@dataclass(frozen=True, slots=True)
class BatchChange:
    labels: Mapping[int, str] = field(default_factory=dict)
    clear: frozenset[int] = frozenset()
    reviewed_scope: frozenset[int] = frozenset()
    rating: str | None = None
    state: str | None = None
    group_id: str | None = None
    only_unknown: bool = False
    source: str = "manual"
    replace_present: bool = False
    confirm_model_output: bool = False

    def apply(
        self, before: AssetState, *, preserve_unknown: frozenset[int] = frozenset()
    ) -> AssetState:
        labels = dict(before.annotations)
        if self.replace_present:
            labels = {
                tag_id: item
                for tag_id, item in labels.items()
                if item.value != "present" or tag_id in self.labels
            }
        if self.confirm_model_output:
            labels = {
                tag_id: replace(item, source=self.source)
                if item.source == MODEL_OUTPUT_SOURCE
                else item
                for tag_id, item in labels.items()
            }
        for tag_id in self.clear:
            labels.pop(tag_id, None)
        for tag_id, value in self.labels.items():
            current = labels.get(tag_id)
            if tag_id in preserve_unknown:
                continue
            if current is None or (
                not self.only_unknown
                and (current.value != value or current.source == MODEL_OUTPUT_SOURCE)
            ):
                labels[tag_id] = Annotation(value, self.source, bool(current and current.reviewed))
        for tag_id in self.reviewed_scope:
            current = labels.get(tag_id)
            labels[tag_id] = (
                Annotation(
                    current.value,
                    self.source if current.source == MODEL_OUTPUT_SOURCE else current.source,
                    True,
                )
                if current is not None
                else Annotation("absent", self.source, True)
            )
        return AssetState(
            self.state or before.state,
            self.rating or before.rating,
            before.group_id if self.group_id is None else self.group_id or None,
            labels,
        )


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def read_state(connection: sqlite3.Connection, sha256: str) -> tuple[AssetState, int]:
    asset = connection.execute(
        "SELECT state, rating, group_id, revision FROM assets WHERE sha256 = ?", (sha256,)
    ).fetchone()
    if asset is None:
        raise ValueError(f"Unknown asset: {sha256}")
    rows = connection.execute(
        "SELECT tag_id, value, source, reviewed FROM asset_tags WHERE sha256 = ?", (sha256,)
    )
    annotations = {
        row["tag_id"]: Annotation(row["value"], row["source"], bool(row["reviewed"]))
        for row in rows
    }
    return AssetState(asset["state"], asset["rating"], asset["group_id"], annotations), asset[
        "revision"
    ]


def write_state(
    connection: sqlite3.Connection, sha256: str, before: AssetState, after: AssetState
) -> None:
    """Persist an asset and its label differences within the caller's transaction."""
    connection.execute(
        """UPDATE assets SET state = ?, rating = ?, group_id = ?, revision = revision + 1
           WHERE sha256 = ?""",
        (after.state, after.rating, after.group_id, sha256),
    )
    connection.executemany(
        "DELETE FROM asset_tags WHERE sha256 = ? AND tag_id = ?",
        [(sha256, tag_id) for tag_id in before.annotations.keys() - after.annotations.keys()],
    )
    connection.executemany(
        """INSERT INTO asset_tags (sha256, tag_id, value, source, reviewed)
           VALUES (?, ?, ?, ?, ?)
           ON CONFLICT(sha256, tag_id) DO UPDATE SET
               value = excluded.value, source = excluded.source, reviewed = excluded.reviewed""",
        [
            (sha256, tag_id, annotation.value, annotation.source, annotation.reviewed)
            for tag_id, annotation in after.annotations.items()
            if before.annotations.get(tag_id) != annotation
        ],
    )


def _encode(state: AssetState) -> str:
    return json.dumps(
        [
            state.state,
            state.rating,
            state.group_id,
            [
                [tag_id, annotation.value, annotation.source, annotation.reviewed]
                for tag_id, annotation in sorted(state.annotations.items())
            ],
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _decode(encoded: str) -> AssetState:
    state, rating, group_id, labels = json.loads(encoded)
    annotations = {
        tag_id: Annotation(value, source, flag) for tag_id, value, source, flag in labels
    }
    return AssetState(state, rating, group_id, annotations)


def latest_rebuild_batch(connection: sqlite3.Connection) -> int:
    row = connection.execute(
        "SELECT value FROM library_metadata WHERE key = 'label_rebuild_batch'"
    ).fetchone()
    return int(row[0]) if row else 0


def explicitly_removed_tags(
    connection: sqlite3.Connection, sha256: str, candidates: set[int]
) -> frozenset[int]:
    """Distinguish never-set labels from labels removed by an edit or undo."""
    if not candidates:
        return frozenset()
    removed: set[int] = set()
    rows = connection.execute(
        """SELECT a.before_state, a.after_state, b.undone_at
           FROM batch_assets a JOIN batches b ON b.id = a.batch_id
           WHERE a.sha256 = ? AND a.batch_id > ? ORDER BY a.batch_id DESC""",
        (sha256, latest_rebuild_batch(connection)),
    )
    for row in rows:
        before = _decode(row["before_state"]).annotations.keys()
        after = _decode(row["after_state"]).annotations.keys()
        cleared = after - before if row["undone_at"] is not None else before - after
        removed.update(candidates.intersection(cleared))
        if removed == candidates:
            break
    return frozenset(removed)


def stage_model_output(
    connection: sqlite3.Connection,
    sha256: str,
    run_id: int,
    *,
    ignore_prior_clears: bool = False,
) -> None:
    """Apply threshold-matched labels to an Output image unless it was edited."""
    edited = connection.execute(
        "SELECT tags_edited FROM workflow_output WHERE sha256 = ?", (sha256,)
    ).fetchone()[0]
    if edited:
        return
    before, _ = read_state(connection, sha256)
    if before.state in {"archived", "excluded"}:
        return
    labels = {
        tag_id: item
        for tag_id, item in before.annotations.items()
        if item.source != MODEL_OUTPUT_SOURCE
    }
    if any(item.value == "present" for item in labels.values()):
        return
    matches = connection.execute(
        """SELECT DISTINCT t.id, t.namespace, t.name_key FROM suggestions s
           JOIN suggestion_runs r ON r.id = s.run_id
           LEFT JOIN tag_merges m ON m.source_id = s.tag_id
           JOIN tags t ON t.id = COALESCE(m.target_id, s.tag_id)
           WHERE r.id = ? AND r.status = 'ready' AND s.decision = 'pending' AND t.active = 1""",
        (run_id,),
    ).fetchall()
    candidates = {row["id"] for row in matches} - labels.keys()
    if not ignore_prior_clears:
        excluded = explicitly_removed_tags(
            connection, sha256, candidates - before.annotations.keys()
        )
        candidates -= excluded
    if len(candidates) > 1 and any(
        row["id"] in candidates
        and row["namespace"] == ""
        and row["name_key"] == OUT_OF_TAG.casefold()
        for row in matches
    ):
        candidates.clear()
    labels.update(
        {tag_id: Annotation("present", MODEL_OUTPUT_SOURCE, False) for tag_id in candidates}
    )
    if labels != before.annotations:
        write_state(connection, sha256, before, replace(before, annotations=labels))


def record_batch(
    connection: sqlite3.Connection,
    updates: Mapping[str, tuple[AssetState, AssetState]],
    *,
    change: BatchChange,
    suggestion_id: int | None = None,
    decision: str | None = None,
) -> int | None:
    if not updates and suggestion_id is None:
        return None
    batch_id = connection.execute(
        """INSERT INTO batches (source, reviewed_scope, created_at, suggestion_id, decision)
           VALUES (?, ?, ?, ?, ?) RETURNING id""",
        (
            change.source,
            json.dumps(sorted(change.reviewed_scope)),
            utc_now(),
            suggestion_id,
            decision,
        ),
    ).fetchone()[0]
    for sha256, (before, after) in updates.items():
        write_state(connection, sha256, before, after)
        if before.annotations != after.annotations:
            connection.execute(
                "UPDATE workflow_output SET tags_edited = 1 WHERE sha256 = ?", (sha256,)
            )
        connection.execute(
            "INSERT INTO batch_assets VALUES (?, ?, ?, ?)",
            (batch_id, sha256, _encode(before), _encode(after)),
        )
    return batch_id


def undo_batch(connection: sqlite3.Connection, batch_id: int) -> None:
    batch = connection.execute(
        "SELECT suggestion_id, decision, undone_at, source FROM batches WHERE id = ?", (batch_id,)
    ).fetchone()
    if batch is None or batch["undone_at"] is not None:
        raise ValueError(f"Batch cannot be undone: {batch_id}")
    if batch["source"] in NON_REVERSIBLE_BATCH_SOURCES or batch_id <= latest_rebuild_batch(
        connection
    ):
        raise ValueError("结构性标签变更、归档或文件删除记录不能通过撤销标注回退。")
    retired = {
        row[0]
        for row in connection.execute(
            """SELECT source_id FROM tag_merges
               UNION SELECT id FROM tags WHERE namespace GLOB ?""",
            (f"{DELETED_TAG_NAMESPACE_PREFIX}*",),
        )
    }
    members = connection.execute(
        "SELECT sha256, before_state, after_state FROM batch_assets WHERE batch_id = ?", (batch_id,)
    ).fetchall()
    for member in members:
        sha256 = member["sha256"]
        later_edit = connection.execute(
            """SELECT 1 FROM batch_assets a JOIN batches b ON b.id = a.batch_id
               WHERE a.sha256 = ? AND a.batch_id > ? AND b.undone_at IS NULL LIMIT 1""",
            (sha256, batch_id),
        ).fetchone()
        current, _ = read_state(connection, sha256)
        before = _decode(member["before_state"])
        if (
            later_edit
            or current != _decode(member["after_state"])
            or retired.intersection(before.annotations)
        ):
            raise ValueError(f"Asset changed after batch {batch_id}: {sha256}")
        write_state(connection, sha256, current, before)
    if batch["suggestion_id"] is not None:
        reverted = connection.execute(
            "UPDATE suggestions SET decision = 'pending' WHERE id = ? AND decision = ?",
            (batch["suggestion_id"], batch["decision"]),
        )
        if reverted.rowcount != 1:
            raise ValueError(f"Suggestion changed after batch {batch_id}")
    connection.execute("UPDATE batches SET undone_at = ? WHERE id = ?", (utc_now(), batch_id))
