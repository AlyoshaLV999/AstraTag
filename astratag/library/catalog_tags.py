"""Tag, alias, namespace group, and dataset-scope mixins for Library."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

from . import tag_groups
from .catalog_helpers import (
    _SOURCE_DATASET_SQL,
    _SOURCE_FOLDER_SQL,
    _SOURCE_TAG_LINK,
    _choice,
    _get_or_create_tag,
    _ids,
    _key,
    _lookup_label,
    _require_tag,
    _tag,
    _text,
)
from .models import (
    DELETED_TAG_NAMESPACE_PREFIX,
    MODEL_OUTPUT_SOURCE,
    OUT_OF_TAG,
    PENDING_REVIEW_GROUP,
    TAG_KINDS,
    Tag,
)
from .schema import connect


class _TagCatalogMixin:
    """Tag vocabulary, alias, and tag-group management operations."""

    def get_or_create_tag(
        self, kind: str, namespace: str, name: str, *, require_unique_name: bool = False
    ) -> Tag:
        """Resolve a name or alias in its own namespace, or create a stable label ID."""
        with connect(self.db_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            return _get_or_create_tag(
                connection, kind, namespace, name, require_unique_name=require_unique_name
            )

    def list_tag_groups(self) -> list[str]:
        """List actual tag groups, including empty groups created by the user."""
        with connect(self.db_path) as connection:
            return tag_groups.listed_groups(connection)

    def create_tag_group(self, name: str) -> str:
        """Register a group independently of its tags or any directory."""
        name = tag_groups.group_name(name)
        with connect(self.db_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            if name in tag_groups.listed_groups(connection):
                raise ValueError(f"标签分组「{name}」已存在。")
            connection.execute("INSERT INTO tag_groups VALUES (?)", (name,))
        return name

    def rename_tag_group(self, old_name: str, new_name: str) -> str:
        """Rename a tag group while keeping all tag IDs and image annotations unchanged."""
        with connect(self.db_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            return tag_groups.rename_group(connection, old_name, new_name)

    def move_tags_to_group(self, tag_ids: Iterable[int], group: str) -> dict[int, int]:
        """Move tags in one transaction and return each changed ID's current identity."""
        with connect(self.db_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            return tag_groups.move_tags(connection, _ids(tag_ids), tag_groups.group_name(group))

    def delete_tag(self, tag_id: int) -> int:
        """Remove every image binding and return the number of positive bindings removed.

        Retain the retired ID to keep previous model artifacts and their history valid.
        Recreating the same label allocates a new ID and has no old image bindings.
        """
        with connect(self.db_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            tag = _require_tag(connection, tag_id)
            namespace = tag["namespace"]
            if not namespace and tag["kind"] == "character" and tag["name_key"] == _key(OUT_OF_TAG):
                raise ValueError("OUTOFTAG 是无关图专用标签，不能删除。")
            if connection.execute(
                "SELECT 1 FROM tag_merges WHERE source_id = ?", (tag_id,)
            ).fetchone():
                raise ValueError("请在图库中删除合并后的标签。")
            if namespace:
                connection.execute("INSERT OR IGNORE INTO tag_groups VALUES (?)", (namespace,))
            # Include any bindings written with older merged IDs by previous catalog clients.
            member_tags = (
                "tag_id = ? OR tag_id IN (SELECT source_id FROM tag_merges WHERE target_id = ?)"
            )
            members = (tag_id, tag_id)
            positive_count = connection.execute(
                f"""SELECT COUNT(DISTINCT sha256) FROM asset_tags
                    WHERE ({member_tags}) AND value = 'present'""",
                members,
            ).fetchone()[0]
            connection.execute(
                f"""UPDATE assets SET revision = revision + 1
                    WHERE sha256 IN (SELECT sha256 FROM asset_tags WHERE {member_tags})""",
                members,
            )
            connection.execute(f"DELETE FROM asset_tags WHERE {member_tags}", members)
            # Reindexing an original folder may still refer to the old name or an alias.
            connection.execute(
                """INSERT INTO tag_origins VALUES (?, ?, ?, ?)
                   ON CONFLICT(kind, namespace, name_key) DO UPDATE SET tag_id = excluded.tag_id""",
                (tag["kind"], namespace, tag["name_key"], tag_id),
            )
            connection.execute(
                """INSERT OR IGNORE INTO tag_origins
                   SELECT ?, ?, name_key, tag_id FROM tag_aliases WHERE tag_id = ?""",
                (tag["kind"], namespace, tag_id),
            )
            connection.execute("DELETE FROM tag_aliases WHERE tag_id = ?", (tag_id,))
            connection.execute(
                "UPDATE tags SET active = 0, namespace = ? WHERE id = ?",
                (f"{DELETED_TAG_NAMESPACE_PREFIX}{tag_id}", tag_id),
            )
            return positive_count

    def prediction_tag_ids(self) -> set[int]:
        """Accept columns from active tags and labels that have since been merged."""
        with connect(self.db_path) as connection:
            return {
                row[0]
                for row in connection.execute(
                    """SELECT id FROM tags WHERE active = 1 AND namespace <> ?
                       UNION SELECT m.source_id FROM tag_merges m
                             JOIN tags t ON t.id = m.target_id WHERE t.active = 1""",
                    (PENDING_REVIEW_GROUP,),
                )
            }

    def list_tags(
        self,
        *,
        kind: str | None = None,
        namespace: str | None = None,
        active_only: bool = True,
        query: str | None = None,
    ) -> list[Tag]:
        """List tags by stable ID, with name and alias search in the selected scope."""
        conditions: list[str] = []
        parameters: list[str] = []
        if kind is not None:
            conditions.append("t.kind = ?")
            parameters.append(_choice(kind, TAG_KINDS, "tag kind"))
        if namespace is not None:
            conditions.append("t.namespace = ?")
            parameters.append(_key(namespace))
        else:
            conditions.append("t.namespace <> ?")
            parameters.append(PENDING_REVIEW_GROUP)
        if active_only:
            conditions.append("t.active = 1")
        if query and (search := _key(query)):
            conditions.append(
                """(instr(t.name_key, ?) > 0 OR EXISTS (
                       SELECT 1 FROM tag_aliases a WHERE a.tag_id = t.id AND instr(a.name_key, ?) > 0
                   ))"""
            )
            parameters.extend((search, search))
        predicate = " AND ".join(conditions) or "1"
        with connect(self.db_path) as connection:
            rows = connection.execute(
                f"SELECT t.* FROM tags t WHERE {predicate} ORDER BY t.id", parameters
            )
            return [_tag(row) for row in rows]

    def get_tag(self, tag_id: int) -> Tag | None:
        """Return a stable tag ID, including retired entries, if registered."""
        _ids((tag_id,))
        with connect(self.db_path) as connection:
            row = connection.execute("SELECT * FROM tags WHERE id = ?", (tag_id,)).fetchone()
            return _tag(row) if row is not None else None

    def add_alias(self, tag_id: int, alias: str) -> None:
        """Add a searchable alias while enforcing unambiguous scoped resolution."""
        alias = _text(alias, "alias")
        name_key = _key(alias)
        with connect(self.db_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            tag = _require_tag(connection, tag_id)
            existing = _lookup_label(connection, tag["kind"], tag["namespace"], name_key)
            if existing is not None and existing["id"] != tag_id:
                raise ValueError(f"Tag name or alias is already in use: {alias}")
            if existing is None:
                connection.execute(
                    "INSERT INTO tag_aliases VALUES (?, ?, ?)", (tag_id, alias, name_key)
                )

    def rename_tag(self, tag_id: int, name: str, *, require_unique_name: bool = False) -> Tag:
        """Rename a stable tag, retaining its previous name as an alias."""
        name = _text(name, "tag name")
        name_key = _key(name)
        if name_key == OUT_OF_TAG.casefold():
            raise ValueError("OUTOFTAG 是无关图专用标签。")
        with connect(self.db_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            tag = _require_tag(connection, tag_id)
            if tag["namespace"] == PENDING_REVIEW_GROUP:
                raise ValueError("待打标目录仅用于浏览，不能重命名。")
            if tag["name_key"] == OUT_OF_TAG.casefold():
                raise ValueError("OUTOFTAG 是无关图专用标签，不能重命名。")
            existing = _lookup_label(connection, tag["kind"], tag["namespace"], name_key)
            if existing is not None and existing["id"] != tag_id:
                raise ValueError(f"标签名或别名「{name}」已在本分组中使用。")
            if require_unique_name:
                duplicate = connection.execute(
                    """SELECT namespace FROM tags WHERE name_key = ? AND active = 1
                       AND namespace <> ? AND id <> ? ORDER BY id LIMIT 1""",
                    (name_key, PENDING_REVIEW_GROUP, tag_id),
                ).fetchone()
                if duplicate is not None:
                    group = duplicate[0]
                    raise ValueError(
                        f"「{name}」已在「{group or '未分组'}」使用，请取一个不同的名称。"
                    )
            if name_key != tag["name_key"]:
                connection.execute(
                    "DELETE FROM tag_aliases WHERE tag_id = ? AND name_key = ?",
                    (tag_id, name_key),
                )
                connection.execute(
                    "INSERT INTO tag_aliases VALUES (?, ?, ?) ON CONFLICT(tag_id,name_key) DO NOTHING",
                    (tag_id, tag["name"], tag["name_key"]),
                )
            row = connection.execute(
                "UPDATE tags SET name = ?, name_key = ? WHERE id = ? RETURNING *",
                (name, name_key, tag_id),
            ).fetchone()
            return _tag(row)

    def set_tag_active(self, tag_id: int, active: bool) -> Tag:
        """Retire or restore a tag without removing historical annotations."""
        if not isinstance(active, bool):
            raise TypeError("Tag active flag must be a boolean")
        with connect(self.db_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            _require_tag(connection, tag_id)
            if (
                active
                and connection.execute(
                    "SELECT 1 FROM tag_merges WHERE source_id = ?", (tag_id,)
                ).fetchone()
            ):
                raise ValueError("已合并的标签使用合并后的记录。")
            row = connection.execute(
                "UPDATE tags SET active = ? WHERE id = ? RETURNING *", (active, tag_id)
            ).fetchone()
            return _tag(row)

    def list_datasets(self) -> list[str]:
        """List legacy source datasets and tag namespaces available for browsing."""
        with connect(self.db_path) as connection:
            rows = connection.execute(
                f"""SELECT dataset FROM (
                        SELECT {_SOURCE_DATASET_SQL} AS dataset FROM asset_sources s
                        UNION
                        SELECT namespace AS dataset FROM tags WHERE active = 1 AND namespace <> ?
                    )
                    WHERE trim(dataset) <> ''
                    ORDER BY dataset COLLATE NOCASE, dataset""",
                (PENDING_REVIEW_GROUP,),
            )
            return [row["dataset"] for row in rows]

    def dataset_tag_ids(self) -> dict[str, set[int]]:
        """Find confirmed tags on legacy dataset members, regardless of tag namespace."""
        result: dict[str, set[int]] = defaultdict(set)
        with connect(self.db_path) as connection:
            rows = connection.execute(
                f"""SELECT DISTINCT source.dataset, label.tag_id
                    FROM (
                        SELECT s.sha256, {_SOURCE_DATASET_SQL} AS dataset FROM asset_sources s
                        WHERE {_SOURCE_TAG_LINK}
                    ) AS source
                    JOIN asset_tags label ON label.sha256 = source.sha256
                    WHERE trim(source.dataset) <> '' AND label.value = 'present'
                      AND label.source <> '{MODEL_OUTPUT_SOURCE}'"""
            )
            for row in rows:
                result[row["dataset"]].add(row["tag_id"])
        return dict(result)

    def legacy_folders(self, dataset: str) -> list[str]:
        """List nonempty folder names recorded in the dataset's legacy sources."""
        with connect(self.db_path) as connection:
            rows = connection.execute(
                f"""SELECT DISTINCT folder FROM (
                        SELECT {_SOURCE_FOLDER_SQL} AS folder
                        FROM asset_sources s WHERE {_SOURCE_DATASET_SQL} = ?
                    )
                    WHERE trim(folder) <> ''
                    ORDER BY folder COLLATE NOCASE, folder""",
                (dataset,),
            )
            return [row["folder"] for row in rows]
