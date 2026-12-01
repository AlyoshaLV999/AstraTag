"""Verification and recovery of a database and its managed byte objects."""

from __future__ import annotations

import shutil
import sqlite3
import tempfile
from collections.abc import Iterable
from contextlib import closing
from itertools import batched
from pathlib import Path

from ..core.image_files import sha256_file
from .models import IntegrityReport
from .objects import managed_object_path, publish_directory, relative_object_path, resolved_within
from .schema import connect


def original_paths(connection: sqlite3.Connection, digests: Iterable[str]) -> dict[str, Path]:
    """Resolve reachable exact SHA-256 locations from the external original index."""
    paths: dict[str, Path] = {}
    for group in batched(digests, 500):
        placeholders = ",".join("?" for _ in group)
        for digest, filename in connection.execute(
            f"""SELECT sha256, path FROM original_files WHERE sha256 IN ({placeholders})
                ORDER BY root = (SELECT value FROM library_metadata
                                  WHERE key = 'original_dataset_root') DESC, path""",
            group,
        ):
            if digest not in paths and (path := Path(filename)).is_file():
                paths[digest] = path
    return paths


def _database_errors(connection: sqlite3.Connection) -> list[str]:
    errors = [row[0] for row in connection.execute("PRAGMA integrity_check") if row[0] != "ok"]
    errors.extend(
        f"Foreign key violation: {tuple(row)}"
        for row in connection.execute("PRAGMA foreign_key_check")
    )
    return errors


def integrity_check(
    root: Path, db_path: Path, staging_path: Path, *, verify_hashes: bool
) -> IntegrityReport:
    """Check recorded objects and identify interrupted imports for reconciliation."""
    with connect(db_path) as connection:
        connection.execute("BEGIN")
        database_errors = _database_errors(connection)
        objects = connection.execute(
            "SELECT sha256, size_bytes, relative_path, state FROM assets ORDER BY sha256"
        ).fetchall()
        originals = original_paths(connection, (row["sha256"] for row in objects))

    missing: list[str] = []
    corrupt: list[str] = []
    expected: set[str] = set()
    for row in objects:
        digest = row["sha256"]
        try:
            path = managed_object_path(root, digest)
        except ValueError as error:
            database_errors.append(str(error))
            continue
        relative_path = path.relative_to(root).as_posix()
        expected.add(relative_path)
        if row["relative_path"] != relative_path:
            database_errors.append(f"Object location does not match content identity: {digest}")
        if not path.is_file():
            path = originals.get(digest, path)
        if not path.is_file():
            if row["state"] != "excluded":
                missing.append(digest)
        elif path.stat().st_size != row["size_bytes"] or (
            verify_hashes and sha256_file(path) != digest
        ):
            corrupt.append(digest)

    orphaned = tuple(
        sorted(
            relative_path
            for path in (root / "objects").glob("*/*")
            if path.is_file()
            and (relative_path := path.relative_to(root).as_posix()) not in expected
        )
    )
    staged = tuple(sorted(path.name for path in staging_path.glob("*.part") if path.is_file()))
    return IntegrityReport(tuple(missing), tuple(corrupt), orphaned, staged, tuple(database_errors))


def backup(root: Path, db_path: Path, destination: Path) -> Path:
    """Copy a consistent database and ensure each referenced object is recoverable."""
    destination = Path(destination).expanduser().resolve()
    if resolved_within(destination, root):
        raise ValueError("A library backup must be outside the source library")
    if destination.exists():
        raise FileExistsError(f"Backup destination already exists: {destination}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=destination.parent, prefix=".library-backup-"
    ) as temporary:
        staged = Path(temporary) / "library"
        staged.mkdir()
        with (
            connect(db_path) as source,
            closing(sqlite3.connect(staged / db_path.name)) as target,
        ):
            source.backup(target)
            if errors := _database_errors(target):
                raise ValueError(f"Cannot back up an inconsistent library: {'; '.join(errors)}")
            objects = target.execute(
                "SELECT sha256, size_bytes, relative_path, state FROM assets ORDER BY sha256"
            ).fetchall()
            originals = original_paths(target, (row[0] for row in objects))
            for digest, size_bytes, relative_path, state in objects:
                expected = relative_object_path(digest)
                if relative_path != expected.as_posix():
                    raise ValueError(f"Object location does not match content identity: {digest}")
                source_file = managed_object_path(root, digest)
                if not source_file.is_file():
                    source_file = originals.get(digest, source_file)
                if not source_file.is_file() and state == "excluded":
                    continue
                copy = staged / expected
                copy.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source_file, copy)
                if copy.stat().st_size != size_bytes or sha256_file(copy) != digest:
                    raise ValueError(f"Cannot back up a damaged object: {digest}")
        publish_directory(staged, destination)
    return destination
