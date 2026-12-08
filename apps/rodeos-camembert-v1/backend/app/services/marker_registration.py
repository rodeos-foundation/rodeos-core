
from __future__ import annotations

import json
import re
import sqlite3

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from ..database import connect


def _migrate_registration_status_constraint(
    db: sqlite3.Connection,
) -> None:
    """Add the superseded status without losing existing registrations."""

    row = db.execute(
        """
        SELECT sql
        FROM sqlite_master
        WHERE type = 'table'
          AND name = 'marker_registration_sets'
        """
    ).fetchone()

    if row is None:
        return

    schema = row["sql"] or ""

    if "'superseded'" in schema:
        return

    db.commit()
    db.execute("PRAGMA foreign_keys = OFF")

    try:
        db.execute("BEGIN IMMEDIATE")

        db.execute(
            """
            CREATE TABLE marker_registration_sets_new (
                id TEXT PRIMARY KEY,
                calibration_id TEXT NOT NULL,
                version INTEGER NOT NULL,
                status TEXT NOT NULL
                    CHECK(status IN (
                        'proposed',
                        'approved',
                        'rejected',
                        'superseded'
                    )),
                source TEXT NOT NULL,
                skeleton_bones TEXT NOT NULL,
                created_at TEXT NOT NULL,
                approved_at TEXT,
                approved_by TEXT,
                rejected_at TEXT,
                rejected_by TEXT,
                UNIQUE(calibration_id, version)
            )
            """
        )

        db.execute(
            """
            INSERT INTO marker_registration_sets_new (
                id, calibration_id, version, status, source,
                skeleton_bones, created_at, approved_at,
                approved_by, rejected_at, rejected_by
            )
            SELECT
                id, calibration_id, version, status, source,
                skeleton_bones, created_at, approved_at,
                approved_by, rejected_at, rejected_by
            FROM marker_registration_sets
            """
        )

        db.execute("DROP TABLE marker_registration_sets")

        db.execute(
            """
            ALTER TABLE marker_registration_sets_new
            RENAME TO marker_registration_sets
            """
        )

        db.commit()

    except Exception:
        db.rollback()
        raise

    finally:
        db.execute("PRAGMA foreign_keys = ON")

    violations = db.execute("PRAGMA foreign_key_check").fetchall()

    if violations:
        raise RuntimeError(
            "Foreign-key violations after registration status migration: "
            f"{violations}"
        )


def _migrate_registration_entries_schema(
    db: sqlite3.Connection,
) -> None:
    """
    Make anatomical_name optional and remove its uniqueness constraint.

    Existing entry IDs and anatomical names are preserved.
    """

    row = db.execute(
        """
        SELECT sql
        FROM sqlite_master
        WHERE type = 'table'
          AND name = 'marker_registration_entries'
        """
    ).fetchone()

    if row is None:
        return

    schema = " ".join((row["sql"] or "").lower().split())

    requires_migration = (
        "anatomical_name text not null" in schema
        or "unique(registration_id, anatomical_name)" in schema
    )

    if not requires_migration:
        return

    db.commit()
    db.execute("PRAGMA foreign_keys = OFF")

    try:
        db.execute("BEGIN IMMEDIATE")

        db.execute(
            """
            CREATE TABLE marker_registration_entries_new (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                registration_id TEXT NOT NULL,
                marker_id TEXT NOT NULL,
                anatomical_name TEXT,
                attached_bone TEXT NOT NULL,
                confidence REAL NOT NULL,
                reasoning TEXT NOT NULL,
                alternative_bones TEXT NOT NULL,
                FOREIGN KEY(registration_id)
                    REFERENCES marker_registration_sets(id)
                    ON DELETE CASCADE,
                UNIQUE(registration_id, marker_id)
            )
            """
        )

        db.execute(
            """
            INSERT INTO marker_registration_entries_new (
                id,
                registration_id,
                marker_id,
                anatomical_name,
                attached_bone,
                confidence,
                reasoning,
                alternative_bones
            )
            SELECT
                id,
                registration_id,
                marker_id,
                anatomical_name,
                attached_bone,
                confidence,
                reasoning,
                alternative_bones
            FROM marker_registration_entries
            """
        )

        db.execute("DROP TABLE marker_registration_entries")

        db.execute(
            """
            ALTER TABLE marker_registration_entries_new
            RENAME TO marker_registration_entries
            """
        )

        db.commit()

    except Exception:
        db.rollback()
        raise

    finally:
        db.execute("PRAGMA foreign_keys = ON")

    violations = db.execute("PRAGMA foreign_key_check").fetchall()

    if violations:
        raise RuntimeError(
            "Foreign-key violations after registration entries migration: "
            f"{violations}"
        )


def initialize_marker_registration_tables() -> None:
    with connect() as db:
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS marker_registration_sets (
                id TEXT PRIMARY KEY,
                calibration_id TEXT NOT NULL,
                version INTEGER NOT NULL,
                status TEXT NOT NULL
                    CHECK(status IN (
                        'proposed',
                        'approved',
                        'rejected',
                        'superseded'
                    )),
                source TEXT NOT NULL,
                skeleton_bones TEXT NOT NULL,
                created_at TEXT NOT NULL,
                approved_at TEXT,
                approved_by TEXT,
                rejected_at TEXT,
                rejected_by TEXT,
                UNIQUE(calibration_id, version)
            )
            """
        )

        db.execute(
            """
            CREATE TABLE IF NOT EXISTS marker_registration_entries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                registration_id TEXT NOT NULL,
                marker_id TEXT NOT NULL,
                anatomical_name TEXT,
                attached_bone TEXT NOT NULL,
                confidence REAL NOT NULL,
                reasoning TEXT NOT NULL,
                alternative_bones TEXT NOT NULL,
                FOREIGN KEY(registration_id)
                    REFERENCES marker_registration_sets(id)
                    ON DELETE CASCADE,
                UNIQUE(registration_id, marker_id)
            )
            """
        )

        db.commit()

        _migrate_registration_status_constraint(db)
        _migrate_registration_entries_schema(db)

        db.execute(
            """
            CREATE INDEX IF NOT EXISTS
            idx_marker_registration_calibration
            ON marker_registration_sets(calibration_id, version)
            """
        )

        db.execute(
            """
            CREATE INDEX IF NOT EXISTS
            idx_marker_registration_status
            ON marker_registration_sets(calibration_id, status)
            """
        )


def _registration_to_dict(
    db: sqlite3.Connection,
    row: sqlite3.Row,
) -> dict[str, Any]:
    entries = db.execute(
        """
        SELECT marker_id, anatomical_name, attached_bone,
               confidence, reasoning, alternative_bones
        FROM marker_registration_entries
        WHERE registration_id = ?
        ORDER BY marker_id
        """,
        (row["id"],),
    ).fetchall()

    return {
        "id": row["id"],
        "calibration_id": row["calibration_id"],
        "version": row["version"],
        "status": row["status"],
        "source": row["source"],
        "skeleton_bones": json.loads(row["skeleton_bones"]),
        "created_at": row["created_at"],
        "approved_at": row["approved_at"],
        "approved_by": row["approved_by"],
        "rejected_at": row["rejected_at"],
        "rejected_by": row["rejected_by"],
        "mappings": [
            {
                "marker_id": entry["marker_id"],
                "anatomical_name": entry["anatomical_name"],
                "attached_bone": entry["attached_bone"],
                "confidence": entry["confidence"],
                "reasoning": entry["reasoning"],
                "alternative_bones": json.loads(
                    entry["alternative_bones"]
                ),
            }
            for entry in entries
        ],
    }


def create_registration_proposal(
    calibration_id: str,
    skeleton_bones: list[str],
    mappings: list[dict[str, Any]],
    source: str = "qwen",
) -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    registration_id = str(uuid4())

    with connect() as db:
        latest = db.execute(
            """
            SELECT MAX(version) AS version
            FROM marker_registration_sets
            WHERE calibration_id = ?
            """,
            (calibration_id,),
        ).fetchone()

        version = (latest["version"] or 0) + 1

        db.execute(
            """
            INSERT INTO marker_registration_sets (
                id, calibration_id, version, status, source,
                skeleton_bones, created_at
            )
            VALUES (?, ?, ?, 'proposed', ?, ?, ?)
            """,
            (
                registration_id,
                calibration_id,
                version,
                source,
                json.dumps(skeleton_bones),
                now,
            ),
        )

        db.executemany(
            """
            INSERT INTO marker_registration_entries (
                registration_id,
                marker_id,
                anatomical_name,
                attached_bone,
                confidence,
                reasoning,
                alternative_bones
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    registration_id,
                    item["marker_id"],
                    item.get("anatomical_name"),
                    item["attached_bone"],
                    item["confidence"],
                    item["reasoning"],
                    json.dumps(item["alternative_bones"]),
                )
                for item in mappings
            ],
        )

        row = db.execute(
            """
            SELECT * FROM marker_registration_sets WHERE id = ?
            """,
            (registration_id,),
        ).fetchone()

        return _registration_to_dict(db, row)


def approve_registration(
    registration_id: str,
    approved_by: str,
) -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()

    with connect() as db:
        row = db.execute(
            """
            SELECT * FROM marker_registration_sets WHERE id = ?
            """,
            (registration_id,),
        ).fetchone()

        if row is None:
            raise KeyError("Registration proposal not found")

        if row["status"] != "proposed":
            raise ValueError(
                f"Cannot approve registration with status '{row['status']}'"
            )

        db.execute(
            """
            UPDATE marker_registration_sets
            SET status = 'superseded'
            WHERE calibration_id = ?
              AND status = 'approved'
            """,
            (row["calibration_id"],),
        )

        db.execute(
            """
            UPDATE marker_registration_sets
            SET status = 'approved',
                approved_at = ?,
                approved_by = ?
            WHERE id = ?
            """,
            (now, approved_by, registration_id),
        )

        approved = db.execute(
            """
            SELECT * FROM marker_registration_sets WHERE id = ?
            """,
            (registration_id,),
        ).fetchone()

        return _registration_to_dict(db, approved)


def reject_registration(
    registration_id: str,
    rejected_by: str,
) -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()

    with connect() as db:
        row = db.execute(
            """
            SELECT * FROM marker_registration_sets WHERE id = ?
            """,
            (registration_id,),
        ).fetchone()

        if row is None:
            raise KeyError("Registration proposal not found")

        if row["status"] != "proposed":
            raise ValueError(
                f"Cannot reject registration with status '{row['status']}'"
            )

        db.execute(
            """
            UPDATE marker_registration_sets
            SET status = 'rejected',
                rejected_at = ?,
                rejected_by = ?
            WHERE id = ?
            """,
            (now, rejected_by, registration_id),
        )

        rejected = db.execute(
            """
            SELECT * FROM marker_registration_sets WHERE id = ?
            """,
            (registration_id,),
        ).fetchone()

        return _registration_to_dict(db, rejected)


def get_registration(
    registration_id: str,
) -> dict[str, Any] | None:
    with connect() as db:
        row = db.execute(
            """
            SELECT * FROM marker_registration_sets WHERE id = ?
            """,
            (registration_id,),
        ).fetchone()

        if row is None:
            return None

        return _registration_to_dict(db, row)


def get_active_registration(
    calibration_id: str,
) -> dict[str, Any] | None:
    with connect() as db:
        row = db.execute(
            """
            SELECT * FROM marker_registration_sets
            WHERE calibration_id = ?
              AND status = 'approved'
            ORDER BY version DESC
            LIMIT 1
            """,
            (calibration_id,),
        ).fetchone()

        if row is None:
            return None

        return _registration_to_dict(db, row)


def list_registrations(
    calibration_id: str,
) -> list[dict[str, Any]]:
    with connect() as db:
        rows = db.execute(
            """
            SELECT * FROM marker_registration_sets
            WHERE calibration_id = ?
            ORDER BY version DESC
            """,
            (calibration_id,),
        ).fetchall()

        return [
            _registration_to_dict(db, row)
            for row in rows
        ]
