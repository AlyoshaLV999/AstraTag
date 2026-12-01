"""Annotation edits, undo history, model suggestions, and soft-deletion mixins."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import batched

from . import annotations, deletion
from .annotations import BatchChange, read_state, record_batch
from .catalog_helpers import (
    _apply_character_change,
    _character_labels,
    _choice,
    _deleted_tags,
    _ids,
    _placeholders,
    _require_tag,
    _text,
)
from .models import (
    ASSET_STATES,
    DELETED_TAG_NAMESPACE_PREFIX,
    MODEL_OUTPUT_SOURCE,
    RATINGS,
    SUGGESTION_STATUSES,
    Suggestion,
    SuggestionRun,
)
from .objects import validate_digest
from .schema import connect


class _AnnotationCatalogMixin:
    """Per-asset tags, batch mutations, undo, suggestions, and Recycle Bin deletion."""

    def get_annotations(self, sha256: str) -> dict[int, str]:
        """Read known present and absent tags. Unlisted IDs are unknown."""
        return {tag_id: item.value for tag_id, item in self.get_tag_records(sha256).items()}

    def get_tag_records(
        self, sha256: str, *, include_model_output: bool = False
    ) -> dict[int, annotations.Annotation]:
        """Read tag values and provenance. Output can include provisional model tags."""
        validate_digest(sha256)
        with connect(self.db_path) as connection:
            connection.execute("BEGIN")
            state, _ = read_state(connection, sha256)
            return {
                tag_id: item
                for tag_id, item in state.annotations.items()
                if include_model_output or item.source != MODEL_OUTPUT_SOURCE
            }

    def get_present_tags_batch(
        self, shas: Iterable[str], *, include_model_output: bool = False
    ) -> dict[str, tuple[tuple[int, str, bool], ...]]:
        """Return active present (tag_id, name, is_model_output) per asset in display order."""
        unique = list(dict.fromkeys(shas))
        if not unique:
            return {}
        source_clause = (
            "" if include_model_output else f"AND label.source <> '{MODEL_OUTPUT_SOURCE}'"
        )
        grouped: dict[str, list[tuple[int, str, bool]]] = defaultdict(list)
        with connect(self.db_path) as connection:
            for chunk in batched(unique, 500):
                rows = connection.execute(
                    f"""SELECT label.sha256, t.id, t.name,
                               (label.source = '{MODEL_OUTPUT_SOURCE}') AS is_model
                        FROM asset_tags label
                        JOIN tags t ON t.id = label.tag_id
                        WHERE label.sha256 IN ({_placeholders(chunk)})
                          AND label.value = 'present'
                          AND t.active = 1
                          {source_clause}
                        ORDER BY t.namespace, t.name, t.id""",
                    chunk,
                )
                for row in rows:
                    grouped[row["sha256"]].append(
                        (row["id"], row["name"], bool(row["is_model"]))
                    )
        return {sha: tuple(items) for sha, items in grouped.items()}

    def apply_batch(
        self,
        shas: Iterable[str],
        *,
        present: Iterable[int] = (),
        absent: Iterable[int] = (),
        clear: Iterable[int] = (),
        reviewed_scope: Iterable[int] = (),
        reject_provisional: bool = False,
        rating: str | None = None,
        state: str | None = None,
        group_id: str | None = None,
        source: str = "manual",
        only_unknown: bool = False,
        replace_present: bool = False,
        expected_revisions: Mapping[str, int] | None = None,
    ) -> int | None:
        """Apply one reversible batch and return its ID, or None if nothing changed.

        Scoped review makes unmarked tags absent only in the explicit scope. Clearing
        restores unknown status. Replacing keeps only the supplied positive labels.
        An empty group ID removes the asset from its group.
        With only_unknown, preserve tags that were explicitly cleared or removed by undo.
        """
        digests = tuple(dict.fromkeys(map(validate_digest, shas)))
        present_ids, absent_ids, cleared, scope = map(
            _ids, (present, absent, clear, reviewed_scope)
        )
        if present_ids & absent_ids or cleared & (present_ids | absent_ids | scope):
            raise ValueError("A tag has conflicting labels or review instructions")
        if only_unknown and (cleared or scope or replace_present):
            raise ValueError("only_unknown cannot clear tags or record scoped review")
        if rating is not None:
            _choice(rating, RATINGS, "rating")
        if state is not None:
            _choice(state, ASSET_STATES, "asset state")
        if group_id is not None:
            group_id = _text(group_id, "work group") if group_id.strip() else ""
        source = _text(source, "annotation source")
        labels = {tag_id: "present" for tag_id in present_ids}
        labels.update({tag_id: "absent" for tag_id in absent_ids})
        if source == MODEL_OUTPUT_SOURCE:
            raise ValueError("Model Output tags must come from inference")
        change = BatchChange(
            labels,
            cleared,
            scope,
            rating,
            state,
            group_id,
            only_unknown,
            source,
            replace_present=replace_present,
        )
        revisions = expected_revisions or {}
        if revisions.keys() - set(digests):
            raise ValueError("Expected revisions include assets outside the batch")
        with connect(self.db_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            deleted = _deleted_tags(connection, present_ids | absent_ids | cleared | scope)
            if deleted:
                raise ValueError(
                    f"标签已删除，请刷新图库（{', '.join(map(str, sorted(deleted)))}）。"
                )
            out_id, character_ids = _character_labels(connection) if present_ids else (None, set())
            archive_tags = (
                {
                    tag_id
                    for (tag_id,) in connection.execute(
                        "SELECT id FROM tags WHERE kind = 'character' AND active = 1"
                    )
                }
                if state == "archived"
                else set()
            )
            updates: dict[str, tuple[annotations.AssetState, annotations.AssetState]] = {}
            for sha256 in digests:
                before, revision = read_state(connection, sha256)
                if reject_provisional and any(
                    item.source == MODEL_OUTPUT_SOURCE
                    for tag_id, item in before.annotations.items() if tag_id in scope
                ):
                    raise ValueError("所选图片中有组内待确认的模型标签，请先处理模型标签或取消选择这些图片。")
                if sha256 in revisions and revisions[sha256] != revision:
                    raise ValueError(f"Asset changed since it was read: {sha256}")
                preserve_unknown = (
                    annotations.explicitly_removed_tags(
                        connection, sha256, labels.keys() - before.annotations.keys()
                    )
                    if only_unknown
                    else frozenset()
                )
                after = _apply_character_change(
                    change, before, out_id, character_ids, preserve_unknown=preserve_unknown
                )
                if (
                    state == "archived"
                    and before.state != "archived"
                    and not any(
                        after.annotations[tag_id].value == "present"
                        and after.annotations[tag_id].source != MODEL_OUTPUT_SOURCE
                        for tag_id in archive_tags.intersection(after.annotations)
                    )
                    and connection.execute(
                        "SELECT 1 FROM workflow_output WHERE sha256 = ? AND dismissed = 0",
                        (sha256,),
                    ).fetchone()
                ):
                    raise ValueError(
                        "Confirm a character tag or OUTOFTAG before archiving this image"
                    )
                if before != after:
                    updates[sha256] = (before, after)
            return record_batch(connection, updates, change=change)

    def latest_batch_id(self, *, source: str | None = None) -> int | None:
        """Find the most recent non-reverted batch, optionally by its origin."""
        with connect(self.db_path) as connection:
            if source is not None:
                row = connection.execute(
                    """SELECT MAX(id) FROM batches WHERE undone_at IS NULL AND id > ?
                       AND source = ?""",
                    (annotations.latest_rebuild_batch(connection), source),
                ).fetchone()
            else:
                blocked = sorted(annotations.NON_REVERSIBLE_BATCH_SOURCES)
                row = connection.execute(
                    f"""SELECT MAX(id) FROM batches WHERE undone_at IS NULL AND id > ?
                       AND source NOT IN ({_placeholders(blocked)})""",
                    (annotations.latest_rebuild_batch(connection), *blocked),
                ).fetchone()
            return row[0]

    def undo_batch(self, batch_id: int) -> None:
        """Undo a whole edit transaction or report a conflicting later modification."""
        with connect(self.db_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            annotations.undo_batch(connection, batch_id)

    def record_suggestions(
        self,
        sha256: str,
        *,
        model_version: str,
        threshold_version: str,
        scores: Mapping[int, float],
        status: str = "ready",
        error: str = "",
        to_output: bool = False,
    ) -> int:
        """Store an inference result and stage threshold matches when published to Output."""
        validate_digest(sha256)
        model_version = _text(model_version, "model version")
        threshold_version = _text(threshold_version, "threshold version")
        _choice(status, SUGGESTION_STATUSES, "suggestion run status")
        tag_ids = _ids(scores)
        if any(not math.isfinite(score) or not 0 <= score <= 1 for score in scores.values()):
            raise ValueError("Suggestion scores must be finite probabilities in [0, 1]")
        with connect(self.db_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            # A tag may have been deleted while the inference job was running.
            deleted = _deleted_tags(connection, tag_ids)
            values = sorted(
                (tag_id, float(score)) for tag_id, score in scores.items() if tag_id not in deleted
            )
            if deleted and not values and status == "ready":
                status = "review"
            payload = json.dumps([status, error, values], ensure_ascii=False, separators=(",", ":"))
            payload_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
            if (
                connection.execute("SELECT 1 FROM assets WHERE sha256 = ?", (sha256,)).fetchone()
                is None
            ):
                raise ValueError(f"Unknown asset: {sha256}")
            row = connection.execute(
                """INSERT INTO suggestion_runs
                   (sha256,model_version,threshold_version,status,error,payload_hash)
                   VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT (sha256,model_version,threshold_version,payload_hash) DO NOTHING
                   RETURNING id""",
                (sha256, model_version, threshold_version, status, error, payload_hash),
            ).fetchone()
            if row is not None:
                run_id = row["id"]
                connection.executemany(
                    "INSERT INTO suggestions (run_id, tag_id, score) VALUES (?, ?, ?)",
                    [(run_id, tag_id, score) for tag_id, score in values],
                )
            else:
                run_id = connection.execute(
                    """SELECT id FROM suggestion_runs WHERE sha256 = ? AND model_version = ?
                       AND threshold_version = ? AND payload_hash = ?""",
                    (sha256, model_version, threshold_version, payload_hash),
                ).fetchone()[0]
            if to_output:
                existing = connection.execute(
                    "SELECT dismissed FROM workflow_output WHERE sha256 = ?", (sha256,)
                ).fetchone()
                re_admitted = bool(existing is not None and existing["dismissed"])
                if re_admitted:
                    connection.execute(
                        """UPDATE workflow_output SET run_id = ?, dismissed = 0, tags_edited = 0
                           WHERE sha256 = ?""",
                        (run_id, sha256),
                    )
                else:
                    connection.execute(
                        """INSERT INTO workflow_output(sha256, run_id) VALUES (?, ?)
                           ON CONFLICT(sha256) DO UPDATE SET run_id = excluded.run_id, dismissed = 0""",
                        (sha256, run_id),
                    )
                annotations.stage_model_output(
                    connection, sha256, run_id, ignore_prior_clears=re_admitted
                )
            return run_id

    def record_suggestions_batch(
        self,
        entries: Sequence[tuple[str, str, str, Mapping[int, float], str, str]],
        *,
        to_output: bool = False,
    ) -> tuple[int, int]:
        """Record a batch of inference results in one transaction; return (queued, untagged)."""
        if not entries:
            return 0, 0
        all_tag_ids: set[int] = set()
        validated: list[tuple[str, str, str, Mapping[int, float], str, str]] = []
        for sha256, model_version, threshold_version, scores, status, error in entries:
            validate_digest(sha256)
            mv = _text(model_version, "model version")
            tv = _text(threshold_version, "threshold version")
            _choice(status, SUGGESTION_STATUSES, "suggestion run status")
            tids = _ids(scores)
            if any(not math.isfinite(score) or not 0 <= score <= 1 for score in scores.values()):
                raise ValueError("Suggestion scores must be finite probabilities in [0, 1]")
            all_tag_ids.update(tids)
            validated.append((sha256, mv, tv, scores, status, error))

        with connect(self.db_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            deleted = _deleted_tags(connection, frozenset(all_tag_ids)) if all_tag_ids else set()
            recorded_shas: list[str] = []
            for sha256, mv, tv, scores, status, error in validated:
                values = sorted(
                    (tag_id, float(score))
                    for tag_id, score in scores.items()
                    if tag_id not in deleted
                )
                if deleted and not values and status == "ready":
                    status = "review"
                payload = json.dumps(
                    [status, error, values], ensure_ascii=False, separators=(",", ":")
                )
                payload_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
                row = connection.execute(
                    """INSERT INTO suggestion_runs
                       (sha256,model_version,threshold_version,status,error,payload_hash)
                       VALUES (?, ?, ?, ?, ?, ?)
                       ON CONFLICT (sha256,model_version,threshold_version,payload_hash) DO NOTHING
                       RETURNING id""",
                    (sha256, mv, tv, status, error, payload_hash),
                ).fetchone()
                if row is not None:
                    run_id = row["id"]
                    if values:
                        connection.executemany(
                            "INSERT INTO suggestions (run_id, tag_id, score) VALUES (?, ?, ?)",
                            [(run_id, tag_id, score) for tag_id, score in values],
                        )
                else:
                    run_id = connection.execute(
                        """SELECT id FROM suggestion_runs WHERE sha256 = ? AND model_version = ?
                           AND threshold_version = ? AND payload_hash = ?""",
                        (sha256, mv, tv, payload_hash),
                    ).fetchone()[0]
                if to_output:
                    existing = connection.execute(
                        "SELECT dismissed FROM workflow_output WHERE sha256 = ?", (sha256,)
                    ).fetchone()
                    re_admitted = bool(existing is not None and existing["dismissed"])
                    if re_admitted:
                        connection.execute(
                            """UPDATE workflow_output SET run_id = ?, dismissed = 0, tags_edited = 0
                               WHERE sha256 = ?""",
                            (run_id, sha256),
                        )
                    else:
                        connection.execute(
                            """INSERT INTO workflow_output(sha256, run_id) VALUES (?, ?)
                               ON CONFLICT(sha256) DO UPDATE SET run_id = excluded.run_id, dismissed = 0""",
                            (sha256, run_id),
                        )
                    annotations.stage_model_output(
                        connection, sha256, run_id, ignore_prior_clears=re_admitted
                    )
                recorded_shas.append(sha256)

            tagged_shas: set[str] = set()
            for chunk in batched(recorded_shas, 500):
                rows = connection.execute(
                    f"""SELECT DISTINCT label.sha256
                        FROM asset_tags label JOIN tags t ON t.id = label.tag_id
                        WHERE label.sha256 IN ({_placeholders(chunk)})
                          AND label.value = 'present' AND t.active = 1""",
                    chunk,
                )
                tagged_shas.update(r[0] for r in rows)
            no_tags = sum(1 for sha in recorded_shas if sha not in tagged_shas)
            return len(recorded_shas), no_tags

    def get_suggestions(self, sha256: str, *, output_only: bool = False) -> list[SuggestionRun]:
        """Return inference runs newest first, with each run's proposals ordered by score."""
        validate_digest(sha256)
        with connect(self.db_path) as connection:
            connection.execute("BEGIN")
            output = (
                "AND r.id = (SELECT run_id FROM workflow_output WHERE sha256 = r.sha256)"
                if output_only
                else ""
            )
            proposals: dict[int, list[Suggestion]] = defaultdict(list)
            seen: set[tuple[int, int]] = set()
            for row in connection.execute(
                f"""SELECT s.id, s.run_id, COALESCE(m.target_id, s.tag_id) AS tag_id,
                           s.score, s.decision
                    FROM suggestions s JOIN suggestion_runs r ON r.id = s.run_id
                    LEFT JOIN tag_merges m ON m.source_id = s.tag_id
                    JOIN tags t ON t.id = COALESCE(m.target_id, s.tag_id)
                    WHERE r.sha256 = ? AND t.namespace NOT GLOB ? {output}
                    ORDER BY s.run_id, s.score DESC, s.tag_id""",
                (sha256, f"{DELETED_TAG_NAMESPACE_PREFIX}*"),
            ):
                key = (row["run_id"], row["tag_id"])
                if key in seen:
                    continue
                seen.add(key)
                proposals[row["run_id"]].append(
                    Suggestion(row["id"], row["tag_id"], row["score"], row["decision"])
                )
            return [
                SuggestionRun(
                    row["id"],
                    row["model_version"],
                    row["threshold_version"],
                    row["status"],
                    row["error"],
                    tuple(proposals.get(row["id"], ())),
                )
                for row in connection.execute(
                    f"SELECT r.* FROM suggestion_runs r WHERE r.sha256 = ? {output} ORDER BY r.id DESC",
                    (sha256,),
                )
            ]

    def review_suggestion(
        self,
        suggestion_id: int,
        accept: bool,
        *,
        expected_revision: int | None = None,
        confirm_absent: bool = False,
    ) -> int | None:
        """Accept a single tag or decline its suggestion, saving a reversible decision."""
        if not isinstance(accept, bool):
            raise TypeError("Suggestion decision must be a boolean")
        decision = "accepted" if accept else "rejected"
        with connect(self.db_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """SELECT COALESCE(m.target_id, s.tag_id) AS tag_id, s.decision, r.sha256,
                          o.run_id IS NOT NULL AS current_output
                   FROM suggestions s JOIN suggestion_runs r ON r.id = s.run_id
                   LEFT JOIN tag_merges m ON m.source_id = s.tag_id
                   LEFT JOIN workflow_output o ON o.run_id = r.id AND o.sha256 = r.sha256
                   WHERE s.id = ?""",
                (suggestion_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Unknown suggestion: {suggestion_id}")
            tag_id = row["tag_id"]
            _require_tag(connection, tag_id)
            if row["decision"] == decision:
                return None
            if row["decision"] != "pending":
                raise ValueError(f"Suggestion already reviewed: {suggestion_id}")
            labels = {tag_id: "present"} if accept else {}
            if not accept and confirm_absent:
                labels[tag_id] = "absent"
            before, revision = read_state(connection, row["sha256"])
            if expected_revision is not None and revision != expected_revision:
                raise ValueError(f"Asset changed since it was read: {row['sha256']}")
            current = before.annotations.get(tag_id)
            clear = (
                frozenset({tag_id})
                if not labels
                and row["current_output"]
                and current
                and current.source == MODEL_OUTPUT_SOURCE
                else frozenset()
            )
            change = BatchChange(labels=labels, clear=clear, source="suggestion")
            out_id, character_ids = _character_labels(connection) if accept else (None, set())
            after = _apply_character_change(change, before, out_id, character_ids)
            updates = {row["sha256"]: (before, after)} if before != after else {}
            connection.execute(
                "UPDATE suggestions SET decision = ? WHERE id = ?", (decision, suggestion_id)
            )
            return record_batch(
                connection, updates, change=change, suggestion_id=suggestion_id, decision=decision
            )

    def trash_assets(
        self,
        shas: Iterable[str],
        *,
        use_trash: bool = True,
        trash_fn: Callable[[str], None] | None = None,
    ) -> deletion.TrashAssetsResult:
        """Move selected assets to Recycle Bin and persist recoverable soft-delete tombstones."""
        return deletion.trash_assets(self, shas, use_trash=use_trash, trash_fn=trash_fn)

    def reconcile_restored_deletions(self) -> deletion.RestoreDeletionsResult:
        """Detect files restored from Recycle Bin and recover their catalog state."""
        return deletion.reconcile_restored_deletions(self)
