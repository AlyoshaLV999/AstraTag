"""SQLite schema and connection handling for the local library."""

from __future__ import annotations

import sqlite3
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import UUID, uuid4

from .annotations import stage_model_output
from .models import DEFAULT_RATING
from .original_review import index_registered_review_paths

SCHEMA_VERSION = 9
BAND_LEGACY_NAMESPACES = ("girls_band_cry", "mygo_pilot", "mygo")

OUTPUT_SCHEMA = """CREATE TABLE workflow_output (
    sha256 TEXT PRIMARY KEY REFERENCES assets(sha256),
    run_id INTEGER NOT NULL REFERENCES suggestion_runs(id),
    dismissed INTEGER NOT NULL DEFAULT 0 CHECK(dismissed IN (0,1)),
    tags_edited INTEGER NOT NULL DEFAULT 0 CHECK(tags_edited IN (0,1))
)"""

ORIGINALS_SCHEMA = (
    """CREATE TABLE original_files (
        path TEXT PRIMARY KEY,
        root TEXT NOT NULL,
        sha256 TEXT NOT NULL CHECK(length(sha256) = 64),
        size_bytes INTEGER NOT NULL CHECK(size_bytes > 0)
    )""",
    "CREATE INDEX original_file_digest ON original_files(sha256)",
    """CREATE TABLE legacy_replacements (
        legacy_sha256 TEXT PRIMARY KEY REFERENCES assets(sha256),
        original_sha256 TEXT NOT NULL REFERENCES assets(sha256),
        CHECK(legacy_sha256 <> original_sha256)
    )""",
)

TAG_GROUP_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS tag_groups (name TEXT PRIMARY KEY)",
    """CREATE TABLE IF NOT EXISTS tag_origins (
        kind TEXT NOT NULL, namespace TEXT NOT NULL, name_key TEXT NOT NULL,
        tag_id INTEGER NOT NULL REFERENCES tags(id),
        PRIMARY KEY (kind, namespace, name_key)
    )""",
    """CREATE TABLE IF NOT EXISTS tag_merges (
        source_id INTEGER PRIMARY KEY REFERENCES tags(id),
        target_id INTEGER NOT NULL REFERENCES tags(id),
        CHECK(source_id <> target_id)
    )""",
)

ORIGINAL_REVIEW_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS original_review_folders (
        path TEXT PRIMARY KEY REFERENCES original_files(path) ON DELETE CASCADE,
        tag_id INTEGER NOT NULL REFERENCES tags(id)
    )""",
    "CREATE INDEX IF NOT EXISTS original_review_tag ON original_review_folders(tag_id, path)",
)

DELETIONS_SCHEMA = """CREATE TABLE IF NOT EXISTS asset_deletions (
    sha256 TEXT PRIMARY KEY REFERENCES assets(sha256),
    previous_state TEXT NOT NULL CHECK(previous_state IN ('unlabeled','review','archived','excluded')),
    previous_output_dismissed INTEGER CHECK(previous_output_dismissed IN (0,1)),
    trashed_paths TEXT NOT NULL,
    deleted_at TEXT NOT NULL,
    batch_id INTEGER REFERENCES batches(id)
)"""

SCHEMA = (
    "CREATE TABLE library_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    f"""CREATE TABLE assets (
        sha256 TEXT PRIMARY KEY CHECK(length(sha256) = 64),
        size_bytes INTEGER NOT NULL CHECK(size_bytes > 0),
        relative_path TEXT NOT NULL UNIQUE,
        state TEXT NOT NULL DEFAULT 'unlabeled'
            CHECK(state IN ('unlabeled','review','archived','excluded')),
        rating TEXT NOT NULL DEFAULT '{DEFAULT_RATING}' CHECK(rating IN ('unknown','sfw','nsfw')),
        group_id TEXT,
        revision INTEGER NOT NULL DEFAULT 0 CHECK(revision >= 0),
        imported_at TEXT NOT NULL
    )""",
    """CREATE TABLE asset_sources (
        id INTEGER PRIMARY KEY,
        sha256 TEXT NOT NULL REFERENCES assets(sha256),
        source_kind TEXT NOT NULL,
        path TEXT NOT NULL,
        provenance TEXT NOT NULL,
        original_sha256 TEXT NOT NULL,
        imported_at TEXT NOT NULL,
        UNIQUE(sha256, source_kind, path, provenance, original_sha256)
    )""",
    """CREATE TABLE tags (
        id INTEGER PRIMARY KEY,
        kind TEXT NOT NULL CHECK(kind IN ('character','work','collection')),
        namespace TEXT NOT NULL,
        name TEXT NOT NULL,
        name_key TEXT NOT NULL,
        active INTEGER NOT NULL DEFAULT 1 CHECK(active IN (0,1)),
        UNIQUE(kind, namespace, name_key)
    )""",
    """CREATE TABLE tag_aliases (
        tag_id INTEGER NOT NULL REFERENCES tags(id),
        alias TEXT NOT NULL,
        name_key TEXT NOT NULL,
        PRIMARY KEY(tag_id, name_key)
    )""",
    """CREATE TABLE asset_tags (
        sha256 TEXT NOT NULL REFERENCES assets(sha256),
        tag_id INTEGER NOT NULL REFERENCES tags(id),
        value TEXT NOT NULL CHECK(value IN ('present','absent')),
        source TEXT NOT NULL,
        reviewed INTEGER NOT NULL CHECK(reviewed IN (0,1)),
        PRIMARY KEY(sha256, tag_id)
    )""",
    """CREATE TABLE suggestion_runs (
        id INTEGER PRIMARY KEY,
        sha256 TEXT NOT NULL REFERENCES assets(sha256),
        model_version TEXT NOT NULL,
        threshold_version TEXT NOT NULL,
        status TEXT NOT NULL CHECK(status IN ('ready','empty','review','error')),
        error TEXT NOT NULL,
        payload_hash TEXT NOT NULL,
        UNIQUE(sha256, model_version, threshold_version, payload_hash)
    )""",
    """CREATE TABLE suggestions (
        id INTEGER PRIMARY KEY,
        run_id INTEGER NOT NULL REFERENCES suggestion_runs(id),
        tag_id INTEGER NOT NULL REFERENCES tags(id),
        score REAL NOT NULL CHECK(score >= 0 AND score <= 1),
        decision TEXT NOT NULL DEFAULT 'pending'
            CHECK(decision IN ('pending','accepted','rejected')),
        UNIQUE(run_id, tag_id)
    )""",
    """CREATE TABLE batches (
        id INTEGER PRIMARY KEY,
        source TEXT NOT NULL,
        reviewed_scope TEXT NOT NULL,
        created_at TEXT NOT NULL,
        undone_at TEXT,
        suggestion_id INTEGER REFERENCES suggestions(id),
        decision TEXT CHECK(decision IN ('accepted','rejected'))
    )""",
    """CREATE TABLE batch_assets (
        batch_id INTEGER NOT NULL REFERENCES batches(id),
        sha256 TEXT NOT NULL REFERENCES assets(sha256),
        before_state TEXT NOT NULL,
        after_state TEXT NOT NULL,
        PRIMARY KEY(batch_id, sha256)
    )""",
    "CREATE INDEX asset_queue ON assets(state, imported_at DESC, sha256)",
    "CREATE INDEX asset_group ON assets(group_id)",
    "CREATE INDEX source_original ON asset_sources(original_sha256, sha256)",
    "CREATE INDEX source_kind ON asset_sources(source_kind, sha256)",
    "CREATE INDEX alias_name ON tag_aliases(name_key, tag_id)",
    "CREATE INDEX tag_matches ON asset_tags(tag_id, value, sha256)",
    "CREATE INDEX asset_history ON batch_assets(sha256, batch_id)",
    OUTPUT_SCHEMA,
    *ORIGINALS_SCHEMA,
    *TAG_GROUP_SCHEMA,
    *ORIGINAL_REVIEW_SCHEMA,
    DELETIONS_SCHEMA,
)


@contextmanager
def connect(db_path: Path, *, read_only: bool = False) -> Iterator[sqlite3.Connection]:
    """Open a short-lived connection and roll back failed transactions."""
    target = db_path.resolve().as_uri() + "?mode=ro" if read_only else db_path
    connection = sqlite3.connect(target, timeout=15, uri=read_only)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        with connection:
            yield connection
    finally:
        connection.close()


def _migrate_default_ratings(connection: sqlite3.Connection) -> None:
    connection.execute(
        "UPDATE assets SET rating = ?, revision = revision + 1 WHERE rating = 'unknown'",
        (DEFAULT_RATING,),
    )
    # Undo checks the saved after-state and can restore the saved before-state.
    for field in ("before_state", "after_state"):
        connection.execute(
            f"""UPDATE batch_assets SET {field} = json_set({field}, '$[1]', ?)
                WHERE json_extract({field}, '$[1]') = 'unknown'""",
            (DEFAULT_RATING,),
        )


def _consolidate_band_tags(connection: sqlite3.Connection) -> None:
    placeholders = ", ".join("?" for _ in BAND_LEGACY_NAMESPACES)
    tags = connection.execute(
        f"""SELECT id, kind, name, name_key FROM tags
            WHERE namespace IN ('band', {placeholders})
            ORDER BY active DESC, id""",
        BAND_LEGACY_NAMESPACES,
    ).fetchall()
    existing = {(tag["kind"], tag["name_key"]) for tag in tags}
    seen: set[tuple[str, str]] = set()
    for tag in tags:
        key = (tag["kind"], tag["name_key"])
        if key not in seen:
            seen.add(key)
            continue
        # Keep the older active tag's name while preserving both IDs and their history.
        suffix = f" [{tag['id']}]"
        name = tag["name"] + suffix
        while (tag["kind"], name_key := unicodedata.normalize("NFC", name).casefold()) in existing:
            name += suffix
        connection.execute(
            "UPDATE tags SET name = ?, name_key = ? WHERE id = ?", (name, name_key, tag["id"])
        )
        existing.add((tag["kind"], name_key))
    connection.execute(
        f"UPDATE tags SET namespace = 'band' WHERE namespace IN ({placeholders})",
        BAND_LEGACY_NAMESPACES,
    )


def initialize(db_path: Path) -> str:
    """Initialize a fresh catalog without reinterpreting newer schemas."""
    with connect(db_path) as connection:
        connection.execute("PRAGMA journal_mode = WAL").fetchone()
        connection.execute("BEGIN IMMEDIATE")
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        if version == 0:
            existing_tables = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' LIMIT 1"
            ).fetchone()
            if existing_tables:
                raise ValueError("Library database has tables without a recognized schema version")
            for statement in SCHEMA:
                connection.execute(statement)
            connection.execute(
                "INSERT INTO library_metadata VALUES ('catalog_id', ?)", (str(uuid4()),)
            )
            connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        elif 1 <= version < SCHEMA_VERSION:
            if version == 1:
                connection.execute(OUTPUT_SCHEMA)
            if version < 3:
                for statement in ORIGINALS_SCHEMA:
                    connection.execute(statement)
            if version < 4:
                _migrate_default_ratings(connection)
            if version < 5:
                _consolidate_band_tags(connection)
            if "tags_edited" not in {
                row["name"] for row in connection.execute("PRAGMA table_info(workflow_output)")
            }:
                connection.execute(
                    "ALTER TABLE workflow_output ADD COLUMN tags_edited INTEGER NOT NULL DEFAULT 0 CHECK(tags_edited IN (0,1))"
                )
            for statement in TAG_GROUP_SCHEMA:
                connection.execute(statement)
            if version < 6:
                for sha, run_id in connection.execute(
                    """SELECT o.sha256, o.run_id FROM workflow_output o
                       JOIN assets a USING(sha256) JOIN suggestion_runs r ON r.id = o.run_id
                       WHERE o.dismissed = 0 AND a.state NOT IN ('archived','excluded')
                         AND r.status = 'ready' AND NOT EXISTS (
                             SELECT 1 FROM legacy_replacements WHERE legacy_sha256 = o.sha256
                         )"""
                ).fetchall():
                    stage_model_output(connection, sha, run_id)
            if version < 8:
                for statement in ORIGINAL_REVIEW_SCHEMA:
                    connection.execute(statement)
                index_registered_review_paths(connection)
            if version < 9:
                connection.execute(DELETIONS_SCHEMA)
            connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        elif version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported library schema {version}; expected {SCHEMA_VERSION}")
        row = connection.execute(
            "SELECT value FROM library_metadata WHERE key = 'catalog_id'"
        ).fetchone()
        if row is None:
            raise ValueError("Library database is missing its catalog ID")
        return str(UUID(row[0]))
