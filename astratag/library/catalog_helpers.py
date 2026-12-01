"""Shared SQL fragments, row mappers, and query-builder helpers for Library."""

from __future__ import annotations

import sqlite3
import unicodedata
from collections.abc import Iterable

from . import annotations, tag_groups
from .annotations import BatchChange
from .models import (
    ASSET_STATES,
    DELETED_TAG_NAMESPACE_PREFIX,
    MODEL_OUTPUT_SOURCE,
    OUT_OF_TAG,
    PENDING_REVIEW_GROUP,
    RATINGS,
    TAG_KINDS,
    Asset,
    AssetSource,
    Tag,
)
from .original_review import review_folder_filter
from .schema import BAND_LEGACY_NAMESPACES

_SOURCE_FIELD_SQL = """
    CASE WHEN json_valid(s.provenance) THEN
        CASE WHEN json_type(s.provenance, '$.{field}') = 'text'
            THEN json_extract(s.provenance, '$.{field}')
        END
    END
"""
_SOURCE_DATASET_RAW_SQL = _SOURCE_FIELD_SQL.format(field="dataset")
_BAND_LEGACY_SQL = ", ".join(f"'{namespace}'" for namespace in BAND_LEGACY_NAMESPACES)
_SOURCE_DATASET_SQL = f"""CASE WHEN lower({_SOURCE_DATASET_RAW_SQL}) IN ({_BAND_LEGACY_SQL})
    THEN 'band' ELSE {_SOURCE_DATASET_RAW_SQL} END"""
_SOURCE_FOLDER_SQL = _SOURCE_FIELD_SQL.format(field="folder")
# A flat original directory records physical placement, not an alias for its tags.
_SOURCE_TAG_LINK = (
    f"(s.source_kind <> 'original_dataset' OR COALESCE({_SOURCE_FOLDER_SQL}, '') <> '')"
)
_TRAINING_MEMBERSHIP = f"""a.state = 'archived' OR (a.state <> 'excluded' AND (
    (a.sha256 IN (SELECT sha256 FROM asset_sources
                   WHERE source_kind NOT IN ('legacy_cache', 'legacy_dataset'))
      AND a.sha256 IN (SELECT label.sha256 FROM asset_tags label JOIN tags t ON t.id = label.tag_id
                       WHERE t.kind = 'character' AND t.active = 1 AND label.source <> '{MODEL_OUTPUT_SOURCE}'))
    OR (NOT EXISTS (SELECT 1 FROM library_metadata WHERE key = 'original_dataset_root')
      AND a.sha256 IN (SELECT sha256 FROM asset_sources WHERE source_kind IN ('legacy_dataset', 'legacy_cache')))
))"""
_NOT_REPLACED = "NOT EXISTS (SELECT 1 FROM legacy_replacements WHERE legacy_sha256 = a.sha256)"
_ACTIVE_OUTPUT = f"o.dismissed = 0 AND a.state NOT IN ('archived', 'excluded') AND {_NOT_REPLACED}"
_OUTPUT_TAGS = """FROM asset_tags assigned JOIN tags t ON t.id = assigned.tag_id
    WHERE assigned.sha256 = o.sha256 AND assigned.value = 'present' AND t.active = 1"""


def _text(value: str, field: str) -> str:
    value = value.strip()
    if not value or "\x00" in value:
        raise ValueError(f"{field} must be nonempty text")
    return unicodedata.normalize("NFC", value)


def _key(value: str) -> str:
    return unicodedata.normalize("NFC", value.strip()).casefold()


def _normalized_groups(groups: Iterable[str]) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            _key(group)
            for group in groups
            if group and _key(group) != PENDING_REVIEW_GROUP
        )
    )


def _output_tag_scope(
    dataset: str | None,
    tag_group: str | None,
    included_tag_groups: Iterable[str] = (),
) -> tuple[str, list[str]]:
    """Match owned tag groups, or historical dataset associations for older callers."""
    if tag_group is not None:
        return "AND COALESCE(NULLIF(t.namespace, ''), t.name_key) = ?", [_key(tag_group)]
    included_groups = _normalized_groups(included_tag_groups)
    if included_groups:
        return (
            f"AND COALESCE(NULLIF(t.namespace, ''), t.name_key) IN ({_placeholders(included_groups)})",
            list(included_groups),
        )
    if dataset is None:
        return "", []
    return (
        f"""AND (COALESCE(NULLIF(t.namespace, ''), t.name_key) = ? OR t.id IN (
            SELECT label.tag_id FROM asset_sources s
            JOIN asset_tags label ON label.sha256 = s.sha256 AND label.value = 'present'
            WHERE {_SOURCE_DATASET_SQL} = ? AND label.source <> '{MODEL_OUTPUT_SOURCE}'
              AND {_SOURCE_TAG_LINK}
        ))""",
        [_key(dataset), dataset],
    )


def _choice(value: str, allowed: tuple[str, ...], field: str) -> str:
    if value not in allowed:
        raise ValueError(f"Invalid {field}: {value}")
    return value


def _asset(row: sqlite3.Row) -> Asset:
    return Asset(
        row["sha256"],
        row["size_bytes"],
        row["state"],
        row["rating"],
        row["group_id"],
        row["relative_path"],
        row["revision"],
    )


def _source(row: sqlite3.Row) -> AssetSource:
    return AssetSource(
        row["id"],
        row["sha256"],
        row["source_kind"],
        row["path"],
        row["provenance"],
        row["original_sha256"] or None,
        row["imported_at"],
    )


def _tag(row: sqlite3.Row) -> Tag:
    return Tag(row["id"], row["kind"], row["namespace"], row["name"], bool(row["active"]))


def _ids(tag_ids: Iterable[int]) -> frozenset[int]:
    result = frozenset(tag_ids)
    if any(type(tag_id) is not int or tag_id <= 0 for tag_id in result):
        raise ValueError("Tag IDs must be positive integers")
    return result


def _placeholders(values: Iterable[int | str]) -> str:
    return ",".join("?" for _ in values)


def _deleted_tags(connection: sqlite3.Connection, tag_ids: frozenset[int]) -> set[int]:
    """Verify that all IDs exist and identify those whose current tag was deleted."""
    if not tag_ids:
        return set()
    namespaces = dict(
        connection.execute(
            f"""SELECT t.id, COALESCE(target.namespace, t.namespace) FROM tags t
                LEFT JOIN tag_merges m ON m.source_id = t.id
                LEFT JOIN tags target ON target.id = m.target_id
                WHERE t.id IN ({_placeholders(tag_ids)})""",
            tuple(tag_ids),
        )
    )
    missing = tag_ids - namespaces.keys()
    if missing:
        raise ValueError(f"Unknown tag IDs: {sorted(missing)}")
    if PENDING_REVIEW_GROUP in namespaces.values():
        raise ValueError("待打标目录仅用于浏览。")
    return {
        tag_id
        for tag_id, namespace in namespaces.items()
        if namespace.startswith(DELETED_TAG_NAMESPACE_PREFIX)
    }


def _lookup_label(
    connection: sqlite3.Connection, kind: str, namespace: str, name_key: str
) -> sqlite3.Row | None:
    return connection.execute(
        """SELECT t.* FROM tags t WHERE t.kind = ? AND t.namespace = ? AND (
               t.name_key = ? OR EXISTS (
                   SELECT 1 FROM tag_aliases a WHERE a.tag_id = t.id AND a.name_key = ?
               )
           )
           ORDER BY t.active DESC, t.name_key = ? DESC, t.id LIMIT 1""",
        (kind, namespace, name_key, name_key, name_key),
    ).fetchone()


def _get_or_create_tag(
    connection: sqlite3.Connection,
    kind: str,
    namespace: str,
    name: str,
    *,
    require_unique_name: bool = False,
    respect_deleted_origins: bool = False,
) -> Tag:
    """Resolve the tag under the caller's write lock, optionally honoring saved deletions."""
    kind = _choice(kind, TAG_KINDS, "tag kind")
    namespace = _key(namespace)
    if namespace == PENDING_REVIEW_GROUP:
        raise ValueError("待打标分组按原图目录自动生成。")
    if "\x00" in namespace or namespace.startswith(DELETED_TAG_NAMESPACE_PREFIX):
        raise ValueError("Invalid tag namespace")
    name = _text(name, "tag name")
    name_key = _key(name)
    existing = _lookup_label(connection, kind, namespace, name_key)
    if existing is None:
        existing = connection.execute(
            """SELECT t.* FROM tag_origins o JOIN tags t ON t.id = o.tag_id
               WHERE o.kind = ? AND o.namespace = ? AND o.name_key = ?
                 AND (? OR t.namespace NOT GLOB ?)""",
            (
                kind,
                namespace,
                name_key,
                respect_deleted_origins,
                f"{DELETED_TAG_NAMESPACE_PREFIX}*",
            ),
        ).fetchone()
    if require_unique_name:
        if tag_groups.group_name(namespace) not in tag_groups.listed_groups(connection):
            raise ValueError("请先选择一个目标分组。")
        if name_key == OUT_OF_TAG.casefold():
            raise ValueError("OUTOFTAG 是无关图专用标签。")
        duplicate = connection.execute(
            """SELECT namespace FROM tags WHERE name_key = ? AND active = 1
               AND namespace <> ? ORDER BY id LIMIT 1""",
            (name_key, PENDING_REVIEW_GROUP),
        ).fetchone()
        if duplicate is not None or existing is not None:
            group = duplicate[0] if duplicate is not None else existing["namespace"]
            raise ValueError(
                f"「{name}」已在「{group or '未分组'}」使用，请使用现有标签或取不同的名称。"
            )
    if existing is not None:
        return _tag(existing)
    row = connection.execute(
        "INSERT INTO tags (kind, namespace, name, name_key) VALUES (?, ?, ?, ?) RETURNING *",
        (kind, namespace, name, name_key),
    ).fetchone()
    return _tag(row)


def _require_tag(connection: sqlite3.Connection, tag_id: int) -> sqlite3.Row:
    _ids((tag_id,))
    row = connection.execute("SELECT * FROM tags WHERE id = ?", (tag_id,)).fetchone()
    if row is None or row["namespace"].startswith(DELETED_TAG_NAMESPACE_PREFIX):
        raise ValueError(f"Unknown tag ID: {tag_id}")
    if row["namespace"] == PENDING_REVIEW_GROUP:
        raise ValueError("待打标目录仅用于浏览。")
    return row


def _character_labels(connection: sqlite3.Connection) -> tuple[int | None, set[int]]:
    rows = connection.execute("SELECT id, namespace, name_key FROM tags WHERE kind = 'character'")
    out_id = None
    character_ids: set[int] = set()
    for row in rows:
        if row["namespace"] == "" and row["name_key"] == _key(OUT_OF_TAG):
            out_id = row["id"]
        else:
            character_ids.add(row["id"])
    return out_id, character_ids


def _apply_character_change(
    change: BatchChange,
    before: annotations.AssetState,
    out_id: int | None,
    character_ids: set[int],
    *,
    preserve_unknown: frozenset[int] = frozenset(),
) -> annotations.AssetState:
    after = change.apply(before, preserve_unknown=preserve_unknown)
    if out_id is None:
        return after
    out_present = change.labels.get(out_id) == "present"
    characters = {
        tag for tag in character_ids.intersection(change.labels) if change.labels[tag] == "present"
    }
    if out_present and characters:
        raise ValueError("OUTOFTAG and character tags cannot both be confirmed")
    if change.only_unknown:
        if out_id in before.annotations and before.annotations[out_id].value == "present":
            for tag in characters - before.annotations.keys():
                after.annotations.pop(tag, None)
        elif (
            out_present
            and out_id not in before.annotations
            and any(
                before.annotations[tag].value == "present"
                for tag in character_ids.intersection(before.annotations)
            )
        ):
            after.annotations.pop(out_id, None)
        return after
    if out_present:
        for tag in character_ids.intersection(after.annotations):
            if after.annotations[tag].value == "present":
                after.annotations.pop(tag)
    elif (
        characters and out_id in after.annotations and after.annotations[out_id].value == "present"
    ):
        after.annotations.pop(out_id)
    return after


def _asset_filter(
    *,
    dataset: str | None = None,
    tag_group: str | None = None,
    included_tag_groups: Iterable[str] = (),
    excluded_tag_groups: Iterable[str] = (),
    legacy_folder: str | None = None,
    state: str | None = None,
    rating: str | None = None,
    tag_ids: Iterable[int] = (),
    match_all: bool = True,
    exact_single_tag: bool = False,
    source_kind: str | None = None,
    source_query: str | None = None,
    group_id: str | None = None,
    output_view: str | int | None = None,
) -> tuple[str, list[str | int]]:
    """Build the common unpaginated gallery predicate for assets and tag counts."""
    conditions = [_NOT_REPLACED]
    parameters: list[str | int] = []
    pending_review = tag_group is not None and _key(tag_group) == PENDING_REVIEW_GROUP
    if pending_review and output_view is not None:
        return "0", []
    included_groups = _normalized_groups(included_tag_groups)
    output_scope, output_parameters = _output_tag_scope(
        dataset if output_view is not None else None,
        tag_group,
        included_groups if output_view is not None else (),
    )
    output_tags = f"{_OUTPUT_TAGS} {output_scope}"
    confirmed_only = (
        f" AND {{alias}}.source <> '{MODEL_OUTPUT_SOURCE}'" if output_view is None else ""
    )
    if output_view is not None:
        output_filter = ["o.sha256 = a.sha256", _ACTIVE_OUTPUT]
        if output_view == "untagged":
            output_filter.append(f"NOT EXISTS (SELECT 1 {_OUTPUT_TAGS})")
        elif isinstance(output_view, int):
            output_filter.append(f"EXISTS (SELECT 1 {output_tags} AND assigned.tag_id = ?)")
            parameters.extend(output_parameters)
            parameters.append(output_view)
        elif output_view == "tagged" or (output_view == "all" and output_scope):
            matches_scope = f"EXISTS (SELECT 1 {output_tags})"
            parameters.extend(output_parameters)
            if (
                output_view == "all"
                and dataset is not None
                and tag_group is None
                and not included_groups
            ):
                # Dataset-scoped queues can also contain a source with no assigned tag.
                matches_scope = f"""({matches_scope} OR (
                    NOT EXISTS (SELECT 1 {_OUTPUT_TAGS}) AND EXISTS (
                        SELECT 1 FROM asset_sources s WHERE s.sha256 = a.sha256
                        AND {_SOURCE_DATASET_SQL} = ?)))"""
                parameters.append(dataset)
            output_filter.append(matches_scope)
        elif output_view != "all":
            raise ValueError(f"Unknown Output view: {output_view}")
        conditions.append(
            f"EXISTS (SELECT 1 FROM workflow_output o WHERE {' AND '.join(output_filter)})"
        )
    if tag_group is not None and not pending_review and output_view in (None, "untagged"):
        conditions.append(
            f"""a.sha256 IN (
                    SELECT label.sha256 FROM asset_tags label JOIN tags t ON t.id = label.tag_id
                    WHERE label.value = 'present' AND t.active = 1
                      AND COALESCE(NULLIF(t.namespace, ''), t.name_key) = ?
                      {confirmed_only.format(alias="label")}
                )"""
        )
        parameters.append(_key(tag_group))
    elif tag_group is None and included_groups and output_view in (None, "untagged"):
        conditions.append(
            f"""a.sha256 IN (
                    SELECT incl_label.sha256 FROM asset_tags incl_label
                    JOIN tags incl_tag ON incl_tag.id = incl_label.tag_id
                    WHERE incl_label.value = 'present' AND incl_tag.active = 1
                      AND COALESCE(NULLIF(incl_tag.namespace, ''), incl_tag.name_key)
                          IN ({_placeholders(included_groups)})
                      {confirmed_only.format(alias="incl_label")}
                )"""
        )
        parameters.extend(included_groups)
    excluded_groups = _normalized_groups(excluded_tag_groups)
    if excluded_groups:
        conditions.append(
            f"""NOT EXISTS (
                    SELECT 1 FROM asset_tags excl_label
                    JOIN tags excl_tag ON excl_tag.id = excl_label.tag_id
                    WHERE excl_label.sha256 = a.sha256
                      AND excl_label.value = 'present'
                      AND excl_tag.active = 1
                      AND COALESCE(NULLIF(excl_tag.namespace, ''), excl_tag.name_key)
                          IN ({_placeholders(excluded_groups)})
                      {confirmed_only.format(alias="excl_label")}
                )"""
        )
        parameters.extend(excluded_groups)
    if legacy_folder is not None:
        if dataset is None:
            raise ValueError("A legacy folder requires a dataset")
        conditions.append(
            f"""a.sha256 IN (
                    SELECT s.sha256 FROM asset_sources s
                    WHERE {_SOURCE_DATASET_SQL} = ? AND {_SOURCE_FOLDER_SQL} = ?
                )"""
        )
        parameters.extend((dataset, legacy_folder))
    elif dataset is not None and output_view in (None, "untagged"):
        conditions.append(
            f"""a.sha256 IN (
                    SELECT s.sha256 FROM asset_sources s WHERE {_SOURCE_DATASET_SQL} = ?
                    UNION ALL
                    SELECT label.sha256 FROM asset_tags label
                    JOIN tags scope ON scope.id = label.tag_id
                    WHERE label.value = 'present' AND COALESCE(NULLIF(scope.namespace, ''), scope.name_key) = ?
                    {confirmed_only.format(alias="label")}
                )"""
        )
        parameters.extend((dataset, _key(dataset)))
    if state is not None:
        conditions.append("a.state = ?")
        parameters.append(_choice(state, ASSET_STATES, "asset state"))
    if rating is not None:
        conditions.append("a.rating = ?")
        parameters.append(_choice(rating, RATINGS, "rating"))
    if group_id is not None:
        group_id = group_id.strip()
        if group_id:
            conditions.append("a.group_id = ?")
            parameters.append(group_id)
        else:
            conditions.append("a.group_id IS NULL")
    if source_kind is not None or source_query:
        source_parts = ["s.sha256 = a.sha256"]
        if source_kind is not None:
            source_parts.append("s.source_kind = ?")
            parameters.append(source_kind)
        if source_query:
            source_parts.append("instr(lower(s.path || char(10) || s.provenance), lower(?)) > 0")
            parameters.append(source_query)
        conditions.append(
            f"EXISTS (SELECT 1 FROM asset_sources s WHERE {' AND '.join(source_parts)})"
        )
    selected = _ids(tag_ids)
    if exact_single_tag and len(selected) != 1:
        raise ValueError("Exact single-tag matching requires one selected tag")
    if pending_review:
        review, review_params = review_folder_filter(
            selected, match_all=match_all, exact_single_tag=exact_single_tag
        )
        conditions.extend(review)
        parameters.extend(review_params)
    elif selected:
        matches = (
            f"FROM asset_tags t WHERE t.sha256 = a.sha256 AND t.value = 'present' "
            f"{confirmed_only.format(alias='t')} "
            f"AND t.tag_id IN ({_placeholders(selected)})"
        )
        parameters.extend(selected)
        if match_all:
            conditions.append(f"(SELECT COUNT(*) {matches}) = ?")
            parameters.append(len(selected))
        else:
            conditions.append(f"EXISTS (SELECT 1 {matches})")
    if exact_single_tag and not pending_review:
        conditions.append(
            "(SELECT COUNT(*) FROM asset_tags exact WHERE exact.sha256 = a.sha256 "
            f"AND exact.value = 'present'{confirmed_only.format(alias='exact')}) = 1"
        )
    return " AND ".join(conditions) or "1", parameters
