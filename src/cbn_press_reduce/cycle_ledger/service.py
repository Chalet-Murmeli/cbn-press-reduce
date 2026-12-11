"""SQLite WAL ledger managing recipe versions, checkpoints, retraction, and rollback."""

from __future__ import annotations

import datetime as dt
import json
import math
import sqlite3
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

from cbn_press_reduce.cycle_ledger.contracts import (
    AnvilCheckpoint,
    EccentricEvidenceRow,
    EccentricReconciliation,
    LedgerSnapshot,
    OptimisticLockError,
    PressBatchCommit,
    RecipeMismatchError,
    ShieldedAnvilRecord,
    SynthesisRecipe,
)

DEFAULT_INITIAL_WEIGHTS: tuple[float, ...] = (0.42, 0.18, 0.25, -0.14, 0.09)
DEFAULT_INITIAL_BIAS: float = 5.20
RECIPE_COLUMNS: tuple[str, ...] = (
    "recipe_id", "version", "active",
    "baseline_oil_mpa", "baseline_power_kw", "baseline_temp_k", "baseline_seal_mm", "baseline_hold_min",
    "scale_oil_mpa", "scale_power_kw", "scale_temp_k", "scale_seal_mm", "scale_hold_min",
    "overpressure_delta_mpa", "max_safe_oil_mpa", "clip_norm", "base_lr", "lr_decay", "l2_reg", "notes", "created_at",
)

SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS synthesis_recipes ("
    "recipe_id TEXT NOT NULL, version INTEGER NOT NULL, active INTEGER NOT NULL DEFAULT 0,"
    "baseline_oil_mpa REAL NOT NULL, baseline_power_kw REAL NOT NULL, baseline_temp_k REAL NOT NULL,"
    "baseline_seal_mm REAL NOT NULL, baseline_hold_min REAL NOT NULL, scale_oil_mpa REAL NOT NULL,"
    "scale_power_kw REAL NOT NULL, scale_temp_k REAL NOT NULL, scale_seal_mm REAL NOT NULL,"
    "scale_hold_min REAL NOT NULL, overpressure_delta_mpa REAL NOT NULL, max_safe_oil_mpa REAL NOT NULL,"
    "clip_norm REAL NOT NULL, base_lr REAL NOT NULL, lr_decay REAL NOT NULL, l2_reg REAL NOT NULL,"
    "notes TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL, PRIMARY KEY (recipe_id, version));"
    "CREATE TABLE IF NOT EXISTS anvil_checkpoints ("
    "ckpt_id INTEGER PRIMARY KEY AUTOINCREMENT, recipe_id TEXT NOT NULL, recipe_version INTEGER NOT NULL,"
    "step_index INTEGER NOT NULL, weights_json TEXT NOT NULL, bias REAL NOT NULL, sample_count INTEGER NOT NULL,"
    "weight_norm REAL NOT NULL, checksum TEXT NOT NULL, rolled_back INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS press_batch_commits ("
    "commit_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_key TEXT NOT NULL UNIQUE, recipe_id TEXT NOT NULL,"
    "recipe_version INTEGER NOT NULL, ckpt_id INTEGER, status TEXT NOT NULL, active_count INTEGER NOT NULL,"
    "blank_count INTEGER NOT NULL, future_excluded INTEGER NOT NULL, max_deviation REAL NOT NULL,"
    "retracted_at TEXT, reason TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS shielded_anvils ("
    "shield_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_key TEXT NOT NULL, press_id TEXT NOT NULL,"
    "anvil_axis TEXT NOT NULL, oil_pressure_mpa REAL NOT NULL, delta_from_median_mpa REAL NOT NULL,"
    "action TEXT NOT NULL, scale_factor REAL NOT NULL, reason TEXT NOT NULL, created_at TEXT NOT NULL,"
    "cycle_ts INTEGER, median_oil_mpa REAL, active_axes INTEGER,"
    "missing_axes_json TEXT NOT NULL DEFAULT '[]', measured_support INTEGER NOT NULL DEFAULT 1);"
)

# Additive columns for databases created by earlier snapshots; ALTER is idempotent via PRAGMA check.
SHIELD_COLUMN_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("cycle_ts", "INTEGER"),
    ("median_oil_mpa", "REAL"),
    ("active_axes", "INTEGER"),
    ("missing_axes_json", "TEXT NOT NULL DEFAULT '[]'"),
    ("measured_support", "INTEGER NOT NULL DEFAULT 1"),
)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")


class CycleLedgerService:
    """Thread-safe SQLite WAL persistence service for cBN press calibration state."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._journal_mode = self._configure_db()
        self._bootstrap_defaults()

    def _configure_db(self) -> str:
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._conn.execute("PRAGMA synchronous = NORMAL;")
            row = self._conn.execute("PRAGMA journal_mode = WAL;").fetchone()
            self._conn.executescript(SCHEMA_SQL)
            self._migrate_shield_columns_unlocked()
            return str(row[0]).lower() if row else "memory"

    def _migrate_shield_columns_unlocked(self) -> None:
        """Add eccentric-evidence columns to legacy ``shielded_anvils`` tables."""
        existing = {
            str(r["name"])
            for r in self._conn.execute("PRAGMA table_info(shielded_anvils)").fetchall()
        }
        for column, ddl in SHIELD_COLUMN_MIGRATIONS:
            if column not in existing:
                self._conn.execute(f"ALTER TABLE shielded_anvils ADD COLUMN {column} {ddl}")

    def _bootstrap_defaults(self) -> None:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM synthesis_recipes").fetchone()
            if row and int(row["cnt"]) > 0:
                return
            now = _utc_now()
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                base = SynthesisRecipe(
                    recipe_id="cbn-std-6x", version=1, active=True,
                    notes="Initial six-anvil cBN synthesis baseline recipe", created_at=now,
                )
                self._insert_recipe_row(base)
                self._insert_checkpoint_row(
                    base.recipe_id, base.version, 0, DEFAULT_INITIAL_WEIGHTS, DEFAULT_INITIAL_BIAS, 0, now
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def close(self) -> None:
        """Close the underlying SQLite connection safely."""
        with self._lock:
            self._conn.close()

    def _insert_recipe_row(self, recipe: SynthesisRecipe) -> None:
        raw = recipe.to_dict()
        raw["active"] = 1 if recipe.active else 0
        raw["created_at"] = recipe.created_at or _utc_now()
        cols = ", ".join(RECIPE_COLUMNS)
        placeholders = ", ".join("?" for _ in RECIPE_COLUMNS)
        self._conn.execute(
            f"INSERT INTO synthesis_recipes ({cols}) VALUES ({placeholders})",
            tuple(raw[c] for c in RECIPE_COLUMNS),
        )

    def _insert_checkpoint_row(
        self, recipe_id: str, recipe_version: int, step_index: int,
        weights: tuple[float, ...], bias: float, sample_count: int, created_at: str,
    ) -> int:
        norm = math.sqrt(sum(w * w for w in weights))
        checksum = AnvilCheckpoint.compute_checksum(recipe_id, recipe_version, step_index, weights, bias)
        cur = self._conn.execute(
            "INSERT INTO anvil_checkpoints (recipe_id, recipe_version, step_index, weights_json, bias, "
            "sample_count, weight_norm, checksum, rolled_back, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)",
            (recipe_id, recipe_version, step_index, json.dumps(list(weights)), float(bias), int(sample_count), norm, checksum, created_at),
        )
        return int(cur.lastrowid)

    @staticmethod
    def _row_to_recipe(row: sqlite3.Row) -> SynthesisRecipe:
        kwargs: dict[str, Any] = {col: row[col] for col in RECIPE_COLUMNS}
        kwargs["active"] = bool(kwargs["active"])
        return SynthesisRecipe(**kwargs)

    @staticmethod
    def _row_to_checkpoint(row: sqlite3.Row) -> AnvilCheckpoint:
        return AnvilCheckpoint(
            int(row["ckpt_id"]), str(row["recipe_id"]), int(row["recipe_version"]),
            int(row["step_index"]), tuple(float(v) for v in json.loads(row["weights_json"])),
            float(row["bias"]), int(row["sample_count"]), float(row["weight_norm"]),
            str(row["checksum"]), bool(row["rolled_back"]), str(row["created_at"]),
        )

    @staticmethod
    def _row_to_commit(row: sqlite3.Row) -> PressBatchCommit:
        return PressBatchCommit(
            int(row["commit_id"]), str(row["batch_key"]), str(row["recipe_id"]),
            int(row["recipe_version"]), int(row["ckpt_id"]) if row["ckpt_id"] is not None else None,
            str(row["status"]), int(row["active_count"]), int(row["blank_count"]),
            int(row["future_excluded"]), float(row["max_deviation"]),
            str(row["retracted_at"]) if row["retracted_at"] else None, str(row["reason"]), str(row["created_at"]),
        )

    def get_active_recipe(self) -> SynthesisRecipe:
        """Fetch the currently active synthesis recipe."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM synthesis_recipes WHERE active = 1 ORDER BY version DESC LIMIT 1"
            ).fetchone()
            if row is None:
                raise RuntimeError("No active synthesis recipe configured in cycle_ledger")
            return self._row_to_recipe(row)

    def list_recipes(self) -> list[SynthesisRecipe]:
        """Return all persisted recipe versions ordered newest first."""
        with self._lock:
            rows = self._conn.execute("SELECT * FROM synthesis_recipes ORDER BY recipe_id ASC, version DESC").fetchall()
            return [self._row_to_recipe(r) for r in rows]

    def publish_recipe(
        self, expected_version: int, updates: dict[str, float | str], recipe_id: str | None = None
    ) -> SynthesisRecipe:
        """Atomically publish a new recipe version guarded by optimistic locking."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT * FROM synthesis_recipes WHERE active = 1 ORDER BY version DESC LIMIT 1"
                ).fetchone()
                if row is None:
                    raise OptimisticLockError("No active recipe available to upgrade")
                current = self._row_to_recipe(row)
                if recipe_id is not None and recipe_id != current.recipe_id:
                    raise OptimisticLockError(f"Active recipe_id is {current.recipe_id}, not {recipe_id}")
                if current.version != expected_version:
                    raise OptimisticLockError(f"Expected version {expected_version}, found {current.version}")

                now = _utc_now()
                self._conn.execute("UPDATE synthesis_recipes SET active = 0 WHERE active = 1")
                allowed = {k: (str(v) if k == "notes" else float(v)) for k, v in updates.items() if k in RECIPE_COLUMNS and k not in {"recipe_id", "version", "active", "created_at"}}
                next_recipe = replace(current, version=current.version + 1, active=True, created_at=now, **allowed)
                self._insert_recipe_row(next_recipe)
                latest = self._latest_valid_checkpoint_unlocked()
                self._insert_checkpoint_row(
                    next_recipe.recipe_id, next_recipe.version, latest.step_index,
                    latest.weights, latest.bias, latest.sample_count, now,
                )
                self._conn.execute("COMMIT")
                return next_recipe
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _latest_valid_checkpoint_unlocked(self) -> AnvilCheckpoint:
        row = self._conn.execute(
            "SELECT * FROM anvil_checkpoints WHERE rolled_back = 0 ORDER BY ckpt_id DESC LIMIT 1"
        ).fetchone()
        if row is None:
            raise RuntimeError("No valid checkpoint found in cycle_ledger")
        return self._row_to_checkpoint(row)

    def get_latest_checkpoint(self) -> AnvilCheckpoint:
        """Return the most recent non-rolled-back checkpoint."""
        with self._lock:
            return self._latest_valid_checkpoint_unlocked()

    def get_commit(self, batch_key: str) -> PressBatchCommit | None:
        """Lookup a batch commit by its idempotency batch_key."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM press_batch_commits WHERE batch_key = ?", (batch_key,)).fetchone()
            return self._row_to_commit(row) if row else None

    def commit_batch(
        self, batch_key: str, recipe_id: str, recipe_version: int, step_index: int,
        weights: tuple[float, ...], bias: float, sample_count: int, active_count: int,
        blank_count: int, future_excluded: int, max_deviation: float,
        shielded_records: Sequence[ShieldedAnvilRecord] = (), status: str = "COMMITTED", reason: str = "",
    ) -> tuple[PressBatchCommit, AnvilCheckpoint, bool]:
        """Atomically persist batch commit, checkpoint, and shielded anvils idempotently."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute("SELECT * FROM press_batch_commits WHERE batch_key = ?", (batch_key,)).fetchone()
                if existing is not None:
                    ckpt = self._latest_valid_checkpoint_unlocked()
                    self._conn.execute("COMMIT")
                    return self._row_to_commit(existing), ckpt, True

                active_row = self._conn.execute("SELECT recipe_id, version FROM synthesis_recipes WHERE active = 1 LIMIT 1").fetchone()
                if active_row is None or str(active_row["recipe_id"]) != recipe_id or int(active_row["version"]) != recipe_version:
                    active_ver = int(active_row["version"]) if active_row else -1
                    raise RecipeMismatchError(f"Stale recipe version {recipe_version}; active version is {active_ver}")

                now = _utc_now()
                ckpt_id = (
                    self._insert_checkpoint_row(recipe_id, recipe_version, step_index, weights, bias, sample_count, now)
                    if status == "COMMITTED" else None
                )
                cur = self._conn.execute(
                    "INSERT INTO press_batch_commits (batch_key, recipe_id, recipe_version, ckpt_id, status, "
                    "active_count, blank_count, future_excluded, max_deviation, retracted_at, reason, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)",
                    (batch_key, recipe_id, recipe_version, ckpt_id, status, int(active_count), int(blank_count), int(future_excluded), float(max_deviation), reason, now),
                )
                for rec in shielded_records:
                    self._conn.execute(
                        "INSERT INTO shielded_anvils (batch_key, press_id, anvil_axis, oil_pressure_mpa, "
                        "delta_from_median_mpa, action, scale_factor, reason, created_at, "
                        "cycle_ts, median_oil_mpa, active_axes, missing_axes_json, measured_support) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            batch_key, rec.press_id, rec.anvil_axis, float(rec.oil_pressure_mpa),
                            float(rec.delta_from_median_mpa), rec.action, float(rec.scale_factor),
                            rec.reason, now, rec.cycle_ts,
                            None if rec.median_oil_mpa is None else float(rec.median_oil_mpa),
                            None if rec.active_axes is None else int(rec.active_axes),
                            json.dumps(list(rec.missing_axes), ensure_ascii=False),
                            1 if rec.measured_support else 0,
                        ),
                    )
                commit_row = self._conn.execute("SELECT * FROM press_batch_commits WHERE commit_id = ?", (int(cur.lastrowid),)).fetchone()
                latest_ckpt = self._latest_valid_checkpoint_unlocked()
                self._conn.execute("COMMIT")
                return self._row_to_commit(commit_row), latest_ckpt, False
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def retract_late_shard(self, batch_key: str, reason: str = "late_shard_retraction") -> AnvilCheckpoint:
        """Retract a committed batch and roll back checkpoints created at or after it."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute("SELECT * FROM press_batch_commits WHERE batch_key = ?", (batch_key,)).fetchone()
                if row is None:
                    raise KeyError(f"Unknown batch_key: {batch_key}")
                target_ckpt = row["ckpt_id"]
                self._conn.execute(
                    "UPDATE press_batch_commits SET status = 'RETRACTED', retracted_at = ?, reason = ? WHERE batch_key = ?",
                    (_utc_now(), reason, batch_key),
                )
                if target_ckpt is not None:
                    self._conn.execute("UPDATE anvil_checkpoints SET rolled_back = 1 WHERE ckpt_id >= ?", (int(target_ckpt),))
                    self._conn.execute(
                        "UPDATE press_batch_commits SET status = 'ROLLED_BACK', reason = ? WHERE ckpt_id > ? AND status = 'COMMITTED'",
                        (f"cascaded_from:{batch_key}", int(target_ckpt)),
                    )
                restored = self._latest_valid_checkpoint_unlocked()
                self._activate_recipe_unlocked(restored.recipe_id, restored.recipe_version)
                self._conn.execute("COMMIT")
                return restored
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def rollback_to_checkpoint(self, ckpt_id: int, reason: str = "operator_rollback") -> AnvilCheckpoint:
        """Roll back ledger state to an earlier checkpoint with full isolation."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                target = self._conn.execute(
                    "SELECT * FROM anvil_checkpoints WHERE ckpt_id = ? AND rolled_back = 0", (int(ckpt_id),)
                ).fetchone()
                if target is None:
                    raise KeyError(f"Checkpoint {ckpt_id} not found or already rolled back")
                self._conn.execute("UPDATE anvil_checkpoints SET rolled_back = 1 WHERE ckpt_id > ?", (int(ckpt_id),))
                self._conn.execute(
                    "UPDATE press_batch_commits SET status = 'ROLLED_BACK', reason = ? WHERE ckpt_id > ? AND status = 'COMMITTED'",
                    (reason, int(ckpt_id)),
                )
                restored = self._row_to_checkpoint(target)
                self._activate_recipe_unlocked(restored.recipe_id, restored.recipe_version)
                self._conn.execute("COMMIT")
                return restored
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _activate_recipe_unlocked(self, recipe_id: str, version: int) -> None:
        self._conn.execute("UPDATE synthesis_recipes SET active = 0 WHERE active = 1")
        self._conn.execute(
            "UPDATE synthesis_recipes SET active = 1 WHERE recipe_id = ? AND version = ?", (recipe_id, version)
        )

    def list_commits(self, limit: int = 50) -> list[PressBatchCommit]:
        """Return recent batch commits ordered newest first."""
        with self._lock:
            rows = self._conn.execute("SELECT * FROM press_batch_commits ORDER BY commit_id DESC LIMIT ?", (int(limit),)).fetchall()
            return [self._row_to_commit(r) for r in rows]

    def get_snapshot(self) -> LedgerSnapshot:
        """Return an atomic diagnostic snapshot of ledger tables and active versions."""
        with self._lock:
            counts = {
                str(r["status"]): int(r["cnt"])
                for r in self._conn.execute("SELECT status, COUNT(*) AS cnt FROM press_batch_commits GROUP BY status").fetchall()
            }
            shielded_row = self._conn.execute("SELECT COUNT(*) AS cnt FROM shielded_anvils").fetchone()
            return LedgerSnapshot(
                journal_mode=self._journal_mode,
                active_recipe=self.get_active_recipe(),
                latest_checkpoint=self._latest_valid_checkpoint_unlocked(),
                committed_batches=counts.get("COMMITTED", 0),
                held_batches=counts.get("HELD", 0),
                retracted_batches=counts.get("RETRACTED", 0),
                rolled_back_batches=counts.get("ROLLED_BACK", 0),
                shielded_anvils_total=int(shielded_row["cnt"]) if shielded_row else 0,
            )

    ECCENTRIC_SELECT_SQL = (
        "SELECT s.shield_id AS shield_id, s.batch_key AS batch_key, s.press_id AS press_id, "
        "s.anvil_axis AS anvil_axis, s.cycle_ts AS cycle_ts, s.oil_pressure_mpa AS oil_pressure_mpa, "
        "s.delta_from_median_mpa AS delta_from_median_mpa, s.median_oil_mpa AS median_oil_mpa, "
        "s.active_axes AS active_axes, s.missing_axes_json AS missing_axes_json, "
        "s.measured_support AS measured_support, s.action AS action, s.scale_factor AS scale_factor, "
        "s.reason AS reason, s.created_at AS created_at, "
        "c.status AS commit_status, c.ckpt_id AS commit_ckpt_id, "
        "c.recipe_id AS recipe_id, c.recipe_version AS recipe_version, "
        "k.rolled_back AS checkpoint_rolled_back "
        "FROM shielded_anvils s "
        "LEFT JOIN press_batch_commits c ON c.batch_key = s.batch_key "
        "LEFT JOIN anvil_checkpoints k ON k.ckpt_id = c.ckpt_id"
    )

    @staticmethod
    def _row_to_eccentric_row(row: sqlite3.Row) -> EccentricEvidenceRow:
        try:
            missing = tuple(str(a) for a in json.loads(row["missing_axes_json"] or "[]"))
        except (ValueError, TypeError):
            missing = ()
        ckpt_rolled_back = bool(int(row["checkpoint_rolled_back"])) if row["checkpoint_rolled_back"] is not None else False
        commit_status = str(row["commit_status"]) if row["commit_status"] is not None else "UNKNOWN"
        commit_ckpt_id = int(row["commit_ckpt_id"]) if row["commit_ckpt_id"] is not None else None
        adopted = (
            commit_status == "COMMITTED"
            and commit_ckpt_id is not None
            and not ckpt_rolled_back
        )
        return EccentricEvidenceRow(
            shield_id=int(row["shield_id"]),
            batch_key=str(row["batch_key"]),
            press_id=str(row["press_id"]),
            anvil_axis=str(row["anvil_axis"]),
            cycle_ts=int(row["cycle_ts"]) if row["cycle_ts"] is not None else None,
            oil_pressure_mpa=float(row["oil_pressure_mpa"]),
            delta_from_median_mpa=float(row["delta_from_median_mpa"]),
            median_oil_mpa=float(row["median_oil_mpa"]) if row["median_oil_mpa"] is not None else None,
            active_axes=int(row["active_axes"]) if row["active_axes"] is not None else None,
            missing_axes=missing,
            measured_support=bool(int(row["measured_support"])) if row["measured_support"] is not None else True,
            action=str(row["action"]),
            scale_factor=float(row["scale_factor"]),
            reason=str(row["reason"]),
            created_at=str(row["created_at"]),
            commit_status=commit_status,
            commit_ckpt_id=commit_ckpt_id,
            recipe_id=str(row["recipe_id"]) if row["recipe_id"] is not None else "",
            recipe_version=int(row["recipe_version"]) if row["recipe_version"] is not None else 0,
            checkpoint_rolled_back=ckpt_rolled_back,
            adopted=adopted,
        )

    def _fetch_eccentric_rows_unlocked(
        self,
        *,
        adopted_only: bool = False,
        batch_key: str | None = None,
        press_id: str | None = None,
        anvil_axis: str | None = None,
        measured_only: bool = False,
    ) -> list[EccentricEvidenceRow]:
        clauses: list[str] = []
        params: list[Any] = []
        if batch_key:
            clauses.append("s.batch_key = ?")
            params.append(batch_key)
        if press_id:
            clauses.append("s.press_id = ?")
            params.append(press_id)
        if anvil_axis:
            clauses.append("s.anvil_axis = ?")
            params.append(anvil_axis)
        if measured_only:
            clauses.append("COALESCE(s.measured_support, 1) = 1")
        sql = self.ECCENTRIC_SELECT_SQL
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY s.shield_id ASC"
        rows = [self._row_to_eccentric_row(r) for r in self._conn.execute(sql, params).fetchall()]
        if adopted_only:
            rows = [r for r in rows if r.adopted]
        return rows

    def list_eccentric_evidence(
        self,
        *,
        adopted_only: bool = False,
        batch_key: str | None = None,
        press_id: str | None = None,
        anvil_axis: str | None = None,
        measured_only: bool = False,
    ) -> list[EccentricEvidenceRow]:
        """List persisted eccentric-load evidence with current adoption verdicts.

        Maintenance callers can inspect ``adopted_only=False`` to see every row that has real
        measured support -- including HELD or later-voided batches -- while reconciliation
        uses ``adopted_only=True`` (or :meth:`reconcile_eccentric_loads`) to keep only evidence
        still adopted by the current calibration checkpoint lineage.
        """
        with self._lock:
            return self._fetch_eccentric_rows_unlocked(
                adopted_only=adopted_only,
                batch_key=batch_key,
                press_id=press_id,
                anvil_axis=anvil_axis,
                measured_only=measured_only,
            )

    def reconcile_eccentric_loads(self) -> EccentricReconciliation:
        """Reconcile all eccentric evidence against the currently adopted calibration.

        A row is adopted iff its batch commit is ``COMMITTED`` and its linked checkpoint is
        still live (``rolled_back=0``). Retracted batches, cascaded ``ROLLED_BACK`` commits,
        HELD batches without checkpoints, and checkpoints superseded by a rollback are all
        excluded from the adopted view even though their audit rows remain in the table.

        The whole join runs under the ledger re-entrant lock, so concurrent rollback/retract
        operations cannot interleave with the reconciliation snapshot.
        """
        with self._lock:
            rows = self._fetch_eccentric_rows_unlocked()
            current = self._latest_valid_checkpoint_unlocked()
            adopted = tuple(r for r in rows if r.adopted)
            voided = tuple(r for r in rows if not r.adopted)

            adopted_keys = tuple(sorted({r.batch_key for r in adopted}))
            voided_keys = tuple(sorted({r.batch_key for r in voided}))
            by_axis: dict[str, dict[str, float]] = {}
            for row in adopted:
                bucket = by_axis.setdefault(
                    row.anvil_axis,
                    {"count": 0.0, "max_delta_mpa": 0.0, "sum_delta_mpa": 0.0},
                )
                bucket["count"] += 1.0
                bucket["sum_delta_mpa"] += row.delta_from_median_mpa
                bucket["max_delta_mpa"] = max(bucket["max_delta_mpa"], row.delta_from_median_mpa)
            for bucket in by_axis.values():
                count = bucket["count"]
                bucket["mean_delta_mpa"] = bucket["sum_delta_mpa"] / count if count else 0.0

            consistent = all(
                r.commit_status == "COMMITTED" and r.commit_ckpt_id is not None
                and not r.checkpoint_rolled_back
                for r in adopted
            )
            return EccentricReconciliation(
                current_ckpt_id=current.ckpt_id,
                current_recipe_id=current.recipe_id,
                current_recipe_version=current.recipe_version,
                total_evidence=len(rows),
                adopted_count=len(adopted),
                voided_count=len(voided),
                adopted_records=adopted,
                voided_records=voided,
                adopted_batch_keys=adopted_keys,
                voided_batch_keys=voided_keys,
                max_adopted_delta_mpa=max((r.delta_from_median_mpa for r in adopted), default=0.0),
                max_voided_delta_mpa=max((r.delta_from_median_mpa for r in voided), default=0.0),
                by_axis=by_axis,
                consistent=consistent,
            )

    # Descriptive alias used by higher-level verification/HTTP facades.
    get_eccentric_reconciliation = reconcile_eccentric_loads
