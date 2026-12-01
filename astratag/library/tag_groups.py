"""Tag-group membership and merges, independent of the files' source directories."""

from __future__ import annotations

import sqlite3
import unicodedata
from collections.abc import Iterable
from dataclasses import replace
from pathlib import PureWindowsPath

from .annotations import Annotation, BatchChange, read_state, record_batch
from .models import MODEL_OUTPUT_SOURCE, OUT_OF_TAG, PENDING_REVIEW_GROUP


def group_name(value: str) -> str:
    """Normalize a tag group that can also be used as an archive directory."""
    name = unicodedata.normalize("NFC", value.strip()).casefold()
    if (
        name in {"", ".", "..", OUT_OF_TAG.casefold(), PENDING_REVIEW_GROUP}
        or name.endswith(".")
        or any(char in '<>:"/\\|?*' or ord(char) < 32 for char in name)
        or PureWindowsPath(name).is_reserved()
    ):
        raise ValueError("请填写有效的标签分组名称。")
    return name


def listed_groups(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute(
        """SELECT name FROM tag_groups
           UNION SELECT namespace AS name FROM tags WHERE active = 1 AND namespace <> ''
           UNION SELECT 'OUTOFTAG' AS name FROM tags WHERE active = 1 AND kind = 'character'
                 AND namespace = '' AND name_key = 'outoftag'
           ORDER BY name COLLATE NOCASE"""
    )
    return [row[0] for row in rows]


def _preferred_annotation(first: Annotation | None, second: Annotation) -> Annotation:
    if first is None:
        return second
    first_rank = (first.source != MODEL_OUTPUT_SOURCE, first.value == "present", first.reviewed)
    second_rank = (second.source != MODEL_OUTPUT_SOURCE, second.value == "present", second.reviewed)
    return second if second_rank > first_rank else first


def _merge_tags(conn: sqlite3.Connection, source: int, target: int) -> None:
    changes = {}
    for (sha,) in conn.execute(
        "SELECT sha256 FROM asset_tags WHERE tag_id = ?", (source,)
    ).fetchall():
        before, _ = read_state(conn, sha)
        labels = dict(before.annotations)
        labels[target] = _preferred_annotation(labels.get(target), labels.pop(source))
        changes[sha] = (before, replace(before, annotations=labels))
    record_batch(conn, changes, change=BatchChange(source="tag_merge"))
    conn.execute(
        """INSERT OR IGNORE INTO tag_aliases (tag_id, alias, name_key)
           SELECT ?, alias, name_key FROM tag_aliases WHERE tag_id = ?""",
        (target, source),
    )
    conn.execute("UPDATE tag_origins SET tag_id = ? WHERE tag_id = ?", (target, source))
    conn.execute("UPDATE tag_merges SET target_id = ? WHERE target_id = ?", (target, source))
    conn.execute("INSERT INTO tag_merges VALUES (?, ?)", (source, target))
    conn.execute("UPDATE tags SET active = 1 WHERE id = ?", (target,))
    # Keep the old ID for model/suggestion history while freeing its former group slot.
    conn.execute(
        "UPDATE tags SET active = 0, namespace = ? WHERE id = ?", (f":merged:{source}", source)
    )


def move_tags(conn: sqlite3.Connection, tag_ids: Iterable[int], destination: str) -> dict[int, int]:
    """Move active labels, merging identical names and types in the destination."""
    if destination not in listed_groups(conn):
        raise ValueError(f"找不到标签分组「{destination}」。")
    moved: dict[int, int] = {}
    for tag_id in sorted(tag_ids):
        source = conn.execute(
            "SELECT * FROM tags WHERE id = ? AND active = 1", (tag_id,)
        ).fetchone()
        if source is None:
            raise ValueError(f"标签已变更，请刷新图库（{tag_id}）。")
        origin, kind, name_key = source["namespace"], source["kind"], source["name_key"]
        if origin == PENDING_REVIEW_GROUP:
            raise ValueError("待打标目录不能转移到其他分组。")
        if not origin and kind == "character" and name_key == OUT_OF_TAG.casefold():
            raise ValueError("OUTOFTAG 使用专用归档位置，不能转移到其他分组。")
        if origin == destination:
            continue
        matches = conn.execute(
            """SELECT id, kind FROM tags WHERE namespace = ? AND name_key = ?
               AND (active = 1 OR kind = ?)""",
            (destination, name_key, kind),
        ).fetchall()
        if any(match["kind"] != kind for match in matches):
            raise ValueError(f"「{source['name']}」与目标分组的同名标签类型不同。")
        conn.execute(
            """INSERT INTO tag_origins VALUES (?, ?, ?, ?)
               ON CONFLICT(kind, namespace, name_key) DO UPDATE SET tag_id = excluded.tag_id""",
            (kind, origin, name_key, tag_id),
        )
        conn.execute(
            """INSERT OR IGNORE INTO tag_origins
               SELECT ?, ?, name_key, ? FROM tag_aliases WHERE tag_id = ?""",
            (kind, origin, tag_id, tag_id),
        )
        if origin:
            conn.execute("INSERT OR IGNORE INTO tag_groups VALUES (?)", (origin,))
        if matches:
            target = matches[0]["id"]
            _merge_tags(conn, tag_id, target)
        else:
            target = tag_id
            conn.execute("UPDATE tags SET namespace = ? WHERE id = ?", (destination, tag_id))
        moved[tag_id] = target
    return moved


def rename_group(conn: sqlite3.Connection, old_name: str, new_name: str) -> str:
    """Rename a tag group while keeping every tag ID and origin history intact."""
    old_key = group_name(old_name)
    new_key = group_name(new_name)
    groups = listed_groups(conn)
    if old_key not in groups:
        raise ValueError(f"找不到标签分组「{old_name}」。")
    if new_key == old_key:
        return new_key
    if new_key in groups:
        raise ValueError(f"标签分组「{new_key}」已存在，请取一个不同的名称。")

    # Preserve original (kind, old_namespace, name_key) -> tag_id mappings for future re-indexing.
    conn.execute(
        """INSERT INTO tag_origins (kind, namespace, name_key, tag_id)
           SELECT kind, namespace, name_key, id FROM tags
           WHERE namespace = ? AND active = 1
           ON CONFLICT(kind, namespace, name_key) DO UPDATE SET tag_id = excluded.tag_id""",
        (old_key,),
    )
    conn.execute(
        """INSERT OR IGNORE INTO tag_origins (kind, namespace, name_key, tag_id)
           SELECT t.kind, t.namespace, a.name_key, t.id
           FROM tags t JOIN tag_aliases a ON a.tag_id = t.id
           WHERE t.namespace = ? AND t.active = 1""",
        (old_key,),
    )
    # Move any retired (inactive) rows out of the destination slot to avoid UNIQUE conflicts.
    conflicting = conn.execute(
        """SELECT retired.id FROM tags retired
           JOIN tags moving
             ON moving.kind = retired.kind AND moving.name_key = retired.name_key
           WHERE retired.namespace = ? AND retired.active = 0
             AND moving.namespace = ? AND moving.active = 1""",
        (new_key, old_key),
    ).fetchall()
    for (retired_id,) in conflicting:
        conn.execute(
            "UPDATE tags SET namespace = ? WHERE id = ?",
            (f":retired:{retired_id}", retired_id),
        )
    conn.execute("UPDATE tags SET namespace = ? WHERE namespace = ? AND active = 1", (new_key, old_key))
    conn.execute("DELETE FROM tag_groups WHERE name = ?", (old_key,))
    conn.execute("INSERT OR IGNORE INTO tag_groups VALUES (?)", (new_key,))
    return new_key
