"""Persistent storage layer for FinSight RiskTag.

Supports SQLite (default, zero-config, local file) and optional PostgreSQL via
DATABASE_URL environment variable or Streamlit secrets (`st.secrets["DATABASE_URL"]`).
Credentials are never hardcoded or logged.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from finsight.config import DEFAULT_DB_PATH, DEFAULT_SETTINGS, demo_invoice_dicts


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


SEED_FEEDBACK_ROWS: list[tuple[int, str, str, int, str]] = [
    (5, "Overview & Import", "CSV validation catches missing columns immediately and the KPI cards stay readable.", 1, "Anonymous"),
    (4, "Invoice Risk", "Plain-English risk reasons and the WhatsApp pre-due check-in save follow-up time.", 0, "Priya · Accounts Lead"),
    (4, "What-If Simulator", "Seeing the exact minimum partial payment needed to exit High Risk is very helpful on calls.", 1, "Anonymous"),
    (5, "Customer 360°", "Buyer reliability grades and repeat-order hold checks prevent risky credit extensions.", 0, "Arjun · Credit Desk"),
    (3, "Payment & Promise Tracker", "Quick-fill presets and the FIFO lump-sum mode speed up posting partial UPI receipts.", 1, "Anonymous"),
    (5, "Owner Summary & Reports", "Close Friday's Gap priority queue makes Thursday collection calls concrete and actionable.", 0, "Vikram · Business Owner"),
]


def get_configured_database_url() -> str | None:
    """Safely check env var or Streamlit secrets for an external Postgres URL."""
    url = os.environ.get("DATABASE_URL") or os.environ.get("FINSIGHT_DATABASE_URL")
    if url:
        return url.strip()
    try:
        import streamlit as st

        if "DATABASE_URL" in st.secrets:
            return str(st.secrets["DATABASE_URL"]).strip()
    except Exception:
        pass
    return None


def get_db_path() -> Path:
    custom = os.environ.get("FINSIGHT_DB_PATH")
    if custom:
        return Path(custom).expanduser().resolve()
    return DEFAULT_DB_PATH


def backend_status() -> dict[str, Any]:
    """Return safe, credential-free status metadata about the active DB backend."""
    ext_url = get_configured_database_url()
    if ext_url and ext_url.startswith(("postgres://", "postgresql://")):
        has_driver = _try_import_psycopg() is not None
        return {
            "backend": "postgresql" if has_driver else "sqlite (fallback)",
            "external_configured": True,
            "driver_available": has_driver,
            "persistent_note": (
                "Connected to external PostgreSQL via DATABASE_URL (survives Streamlit Cloud restarts)."
                if has_driver
                else "DATABASE_URL is set, but psycopg/psycopg2-binary is not installed. Falling back to local SQLite."
            ),
            "db_path": str(get_db_path()) if not has_driver else "Managed external PostgreSQL (URL hidden)",
        }
    db_path = get_db_path()
    return {
        "backend": "sqlite",
        "external_configured": False,
        "driver_available": False,
        "persistent_note": (
            "Using local SQLite database. Data persists across app refreshes and restarts locally. "
            "On Streamlit Community Cloud, local disk may be ephemeral across redeployments—export a backup "
            "or configure DATABASE_URL (e.g., free Neon/Supabase PostgreSQL) for cloud durability."
        ),
        "db_path": str(db_path),
    }


def _try_import_psycopg() -> Any:
    try:
        import psycopg  # type: ignore

        return ("psycopg", psycopg)
    except ImportError:
        pass
    try:
        import psycopg2  # type: ignore

        return ("psycopg2", psycopg2)
    except ImportError:
        pass
    return None


class FinSightDatabase:
    """Reliable SQLite-backed repository (with optional Postgres URL support)."""

    def __init__(self, db_path: Path | str | None = None, database_url: str | None = None):
        self.db_path = Path(db_path) if db_path else get_db_path()
        self.database_url = database_url if database_url is not None else get_configured_database_url()
        self._pg_info = None
        if self.database_url and self.database_url.startswith(("postgres://", "postgresql://")):
            self._pg_info = _try_import_psycopg()
        self.use_postgres = self._pg_info is not None

        if not self.use_postgres:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    def _placeholder(self) -> str:
        return "%s" if self.use_postgres else "?"

    @contextmanager
    def _connect(self) -> Iterator[Any]:
        if self.use_postgres:
            driver_name, driver = self._pg_info
            conn = driver.connect(self.database_url)
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
        else:
            conn = sqlite3.connect(str(self.db_path), timeout=15)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _fetchall(self, conn: Any, query: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        cur = conn.cursor()
        cur.execute(query, params)
        rows = cur.fetchall()
        if self.use_postgres:
            cols = [desc[0] for desc in cur.description]
            return [dict(zip(cols, r)) for r in rows]
        return [dict(r) for r in rows]

    def _fetchone(self, conn: Any, query: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        rows = self._fetchall(conn, query, params)
        return rows[0] if rows else None

    def init_schema(self) -> None:
        auto_pk = "SERIAL PRIMARY KEY" if self.use_postgres else "INTEGER PRIMARY KEY AUTOINCREMENT"
        statements = [
            """
            CREATE TABLE IF NOT EXISTS customers (
                name TEXT PRIMARY KEY,
                contact_email TEXT DEFAULT '',
                contact_phone TEXT DEFAULT '',
                notes TEXT DEFAULT '',
                updated_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS invoices (
                id TEXT PRIMARY KEY,
                customer TEXT NOT NULL,
                amount REAL NOT NULL,
                outstanding_balance REAL NOT NULL,
                due_date TEXT NOT NULL,
                invoice_date TEXT DEFAULT '',
                avg_past_delay_days REAL,
                usual_order_size REAL,
                promise_date TEXT DEFAULT '',
                paid_amount REAL NOT NULL DEFAULT 0,
                actual_paid_date TEXT DEFAULT '',
                source TEXT DEFAULT 'manual',
                is_demo INTEGER NOT NULL DEFAULT 0,
                notes TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS payments (
                id {auto_pk},
                invoice_id TEXT NOT NULL,
                amount REAL NOT NULL,
                mode TEXT NOT NULL,
                payment_date TEXT NOT NULL,
                reference TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (invoice_id) REFERENCES invoices(id) ON DELETE CASCADE
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS promises (
                id {auto_pk},
                invoice_id TEXT NOT NULL,
                promise_date TEXT NOT NULL,
                status TEXT DEFAULT 'ACTIVE',
                note TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (invoice_id) REFERENCES invoices(id) ON DELETE CASCADE
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS activity_log (
                id {auto_pk},
                action TEXT NOT NULL,
                details TEXT DEFAULT '',
                category TEXT DEFAULT 'GENERAL',
                entity_id TEXT DEFAULT '',
                created_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS historical_outcomes (
                id {auto_pk},
                invoice_id TEXT NOT NULL,
                customer TEXT NOT NULL,
                amount REAL NOT NULL,
                due_date TEXT NOT NULL,
                invoice_date TEXT DEFAULT '',
                avg_past_delay_days REAL,
                usual_order_size REAL,
                actual_paid_date TEXT DEFAULT '',
                payment_delay_days REAL,
                is_late INTEGER NOT NULL,
                dataset_name TEXT DEFAULT 'uploaded',
                created_at TEXT NOT NULL
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS feedback (
                id {auto_pk},
                created_at TEXT NOT NULL,
                rating INTEGER NOT NULL,
                category TEXT NOT NULL,
                comment TEXT DEFAULT '',
                is_anonymous INTEGER NOT NULL DEFAULT 1,
                submitted_by TEXT DEFAULT ''
            )
            """,
        ]
        with self._connect() as conn:
            cur = conn.cursor()
            for stmt in statements:
                cur.execute(stmt)
            # Safe schema migrations for existing databases
            self._run_migrations(conn)
            # Ensure default settings exist
            now = _now_iso()
            p = self._placeholder()
            for k, v in DEFAULT_SETTINGS.items():
                if self.use_postgres:
                    cur.execute(
                        f"INSERT INTO settings (key, value, updated_at) VALUES ({p}, {p}, {p}) ON CONFLICT (key) DO NOTHING",
                        (k, v, now),
                    )
                else:
                    cur.execute(
                        f"INSERT OR IGNORE INTO settings (key, value, updated_at) VALUES ({p}, {p}, {p})",
                        (k, v, now),
                    )
        self.ensure_feedback_seeded()

    def _run_migrations(self, conn: Any) -> None:
        """Apply idempotent schema migrations so older SQLite/Postgres DBs upgrade safely."""
        cur = conn.cursor()
        if self.use_postgres:
            cur.execute("ALTER TABLE invoices ADD COLUMN IF NOT EXISTS is_demo INTEGER NOT NULL DEFAULT 0")
            cur.execute("ALTER TABLE activity_log ADD COLUMN IF NOT EXISTS category TEXT DEFAULT 'GENERAL'")
            cur.execute("ALTER TABLE activity_log ADD COLUMN IF NOT EXISTS entity_id TEXT DEFAULT ''")
        else:
            inv_cols = {r[1] for r in cur.execute("PRAGMA table_info(invoices)").fetchall()}
            if "is_demo" not in inv_cols:
                cur.execute("ALTER TABLE invoices ADD COLUMN is_demo INTEGER NOT NULL DEFAULT 0")
            act_cols = {r[1] for r in cur.execute("PRAGMA table_info(activity_log)").fetchall()}
            if "category" not in act_cols:
                cur.execute("ALTER TABLE activity_log ADD COLUMN category TEXT DEFAULT 'GENERAL'")
            if "entity_id" not in act_cols:
                cur.execute("ALTER TABLE activity_log ADD COLUMN entity_id TEXT DEFAULT ''")
        # Backfill is_demo flag for legacy seeded rows
        cur.execute("UPDATE invoices SET is_demo = 1 WHERE source = 'demo' AND is_demo = 0")

    def ensure_seeded(self) -> bool:
        """Seed the 19 demo invoices only if the database is completely empty."""
        with self._connect() as conn:
            row = self._fetchone(conn, "SELECT COUNT(*) AS cnt FROM invoices")
            if row and int(row["cnt"]) > 0:
                return False
        self.bulk_upsert_invoices(demo_invoice_dicts(), mode="replace", log_action="Loaded initial 19 sample invoices")
        return True

    def ensure_feedback_seeded(self) -> bool:
        """Seed 6 realistic initial feedback entries if the feedback table is empty."""
        with self._connect() as conn:
            row = self._fetchone(conn, "SELECT COUNT(*) AS cnt FROM feedback")
            if row and int(row["cnt"]) > 0:
                return False
            now = _now_iso()
            p = self._placeholder()
            cur = conn.cursor()
            for rating, category, comment, is_anon, submitted_by in SEED_FEEDBACK_ROWS:
                cur.execute(
                    f"""
                    INSERT INTO feedback (created_at, rating, category, comment, is_anonymous, submitted_by)
                    VALUES ({','.join([p]*6)})
                    """,
                    (now, int(rating), category, comment, int(is_anon), submitted_by),
                )
        return True

    def reset_to_demo(self) -> None:
        """Reset active invoices, payments, promises, feedback, and log to initial demo state."""
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute("DELETE FROM payments")
            cur.execute("DELETE FROM promises")
            cur.execute("DELETE FROM invoices")
            cur.execute("DELETE FROM customers")
            cur.execute("DELETE FROM activity_log")
            cur.execute("DELETE FROM feedback")
        self.ensure_feedback_seeded()
        self.bulk_upsert_invoices(demo_invoice_dicts(), mode="replace", log_action="Reset workspace to 19 sample invoices")

    def clear_all_invoices(self) -> None:
        """Clear all active invoice records while preserving historical ML datasets & settings."""
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute("DELETE FROM payments")
            cur.execute("DELETE FROM promises")
            cur.execute("DELETE FROM invoices")
        self.log_activity("Cleared active invoices", "Removed all active invoice records.")

    # ---------- Invoices ----------

    def list_invoices(self, *, scope: str = "all") -> list[dict[str, Any]]:
        """Return invoices filtered by scope: 'all', 'live', or 'demo'."""
        with self._connect() as conn:
            if scope == "live":
                return self._fetchall(
                    conn, "SELECT * FROM invoices WHERE COALESCE(is_demo, 0) = 0 ORDER BY due_date ASC, id ASC"
                )
            if scope == "demo":
                return self._fetchall(
                    conn, "SELECT * FROM invoices WHERE COALESCE(is_demo, 0) = 1 ORDER BY due_date ASC, id ASC"
                )
            return self._fetchall(conn, "SELECT * FROM invoices ORDER BY due_date ASC, id ASC")

    def count_by_scope(self) -> dict[str, int]:
        with self._connect() as conn:
            rows = self._fetchall(conn, "SELECT COALESCE(is_demo, 0) AS d, COUNT(*) AS cnt FROM invoices GROUP BY d")
            out = {"live": 0, "demo": 0}
            for r in rows:
                if int(r["d"]) == 1:
                    out["demo"] += int(r["cnt"])
                else:
                    out["live"] += int(r["cnt"])
            return out

    def get_invoice(self, invoice_id: str) -> dict[str, Any] | None:
        p = self._placeholder()
        with self._connect() as conn:
            return self._fetchone(conn, f"SELECT * FROM invoices WHERE id = {p}", (invoice_id,))

    def invoice_ids_lower(self) -> set[str]:
        with self._connect() as conn:
            rows = self._fetchall(conn, "SELECT id FROM invoices")
            return {str(r["id"]).strip().lower() for r in rows}

    def upsert_invoice(self, data: dict[str, Any]) -> None:
        now = _now_iso()
        p = self._placeholder()
        inv_id = str(data["id"]).strip()
        customer = str(data["customer"]).strip()
        amount = float(data["amount"])
        balance = float(data["outstanding_balance"])
        paid_amount = float(data.get("paid_amount", max(0.0, amount - balance)))
        due_date = str(data["due_date"]).strip()
        invoice_date = str(data.get("invoice_date") or "").strip()
        avg_delay = data.get("avg_past_delay_days")
        avg_delay = float(avg_delay) if avg_delay not in (None, "") else None
        usual_size = data.get("usual_order_size")
        usual_size = float(usual_size) if usual_size not in (None, "") else None
        promise_date = str(data.get("promise_date") or "").strip()
        actual_paid_date = str(data.get("actual_paid_date") or "").strip()
        source = str(data.get("source") or "manual").strip()
        is_demo = 1 if (data.get("is_demo") in (1, True, "1") or source == "demo") else 0
        notes = str(data.get("notes") or "").strip()

        if amount <= 0:
            raise ValueError("Invoice amount must be greater than 0.")
        if balance < 0 or balance > amount + 1e-6:
            raise ValueError("Outstanding balance must be between 0 and the invoice amount.")
        balance = min(balance, amount)

        with self._connect() as conn:
            cur = conn.cursor()
            if self.use_postgres:
                cur.execute(
                    f"""
                    INSERT INTO customers (name, updated_at) VALUES ({p}, {p})
                    ON CONFLICT (name) DO UPDATE SET updated_at = EXCLUDED.updated_at
                    """,
                    (customer, now),
                )
                cur.execute(
                    f"""
                    INSERT INTO invoices (
                        id, customer, amount, outstanding_balance, due_date, invoice_date,
                        avg_past_delay_days, usual_order_size, promise_date, paid_amount,
                        actual_paid_date, source, is_demo, notes, created_at, updated_at
                    ) VALUES ({','.join([p]*16)})
                    ON CONFLICT (id) DO UPDATE SET
                        customer=EXCLUDED.customer,
                        amount=EXCLUDED.amount,
                        outstanding_balance=EXCLUDED.outstanding_balance,
                        due_date=EXCLUDED.due_date,
                        invoice_date=EXCLUDED.invoice_date,
                        avg_past_delay_days=EXCLUDED.avg_past_delay_days,
                        usual_order_size=EXCLUDED.usual_order_size,
                        promise_date=EXCLUDED.promise_date,
                        paid_amount=EXCLUDED.paid_amount,
                        actual_paid_date=EXCLUDED.actual_paid_date,
                        source=EXCLUDED.source,
                        is_demo=EXCLUDED.is_demo,
                        notes=EXCLUDED.notes,
                        updated_at=EXCLUDED.updated_at
                    """,
                    (
                        inv_id, customer, amount, balance, due_date, invoice_date,
                        avg_delay, usual_size, promise_date, paid_amount,
                        actual_paid_date, source, is_demo, notes, now, now,
                    ),
                )
            else:
                cur.execute(
                    f"INSERT OR IGNORE INTO customers (name, updated_at) VALUES ({p}, {p})",
                    (customer, now),
                )
                cur.execute(
                    f"""
                    INSERT INTO invoices (
                        id, customer, amount, outstanding_balance, due_date, invoice_date,
                        avg_past_delay_days, usual_order_size, promise_date, paid_amount,
                        actual_paid_date, source, is_demo, notes, created_at, updated_at
                    ) VALUES ({','.join([p]*16)})
                    ON CONFLICT(id) DO UPDATE SET
                        customer=excluded.customer,
                        amount=excluded.amount,
                        outstanding_balance=excluded.outstanding_balance,
                        due_date=excluded.due_date,
                        invoice_date=excluded.invoice_date,
                        avg_past_delay_days=excluded.avg_past_delay_days,
                        usual_order_size=excluded.usual_order_size,
                        promise_date=excluded.promise_date,
                        paid_amount=excluded.paid_amount,
                        actual_paid_date=excluded.actual_paid_date,
                        source=excluded.source,
                        is_demo=excluded.is_demo,
                        notes=excluded.notes,
                        updated_at=excluded.updated_at
                    """,
                    (
                        inv_id, customer, amount, balance, due_date, invoice_date,
                        avg_delay, usual_size, promise_date, paid_amount,
                        actual_paid_date, source, is_demo, notes, now, now,
                    ),
                )

    def bulk_upsert_invoices(
        self,
        records: list[dict[str, Any]],
        *,
        mode: str = "skip",
        log_action: str | None = None,
    ) -> dict[str, int]:
        """Insert or update invoices in bulk.

        mode:
          - 'replace': replace entire active invoice list with records
          - 'skip': insert only new invoice IDs, skip existing
          - 'update': insert new IDs and update existing ones
        """
        existing = self.invoice_ids_lower()
        inserted = 0
        updated = 0
        skipped = 0

        if mode == "replace":
            with self._connect() as conn:
                cur = conn.cursor()
                cur.execute("DELETE FROM payments")
                cur.execute("DELETE FROM promises")
                cur.execute("DELETE FROM invoices")
            existing = set()

        for rec in records:
            key = str(rec["id"]).strip().lower()
            if key in existing:
                if mode == "skip":
                    skipped += 1
                    continue
                self.upsert_invoice(rec)
                updated += 1
            else:
                self.upsert_invoice(rec)
                existing.add(key)
                inserted += 1

        if log_action:
            self.log_activity(
                log_action,
                f"Inserted: {inserted}, Updated: {updated}, Skipped duplicates: {skipped}.",
            )
        return {"inserted": inserted, "updated": updated, "skipped": skipped}

    def delete_invoice(self, invoice_id: str) -> None:
        p = self._placeholder()
        with self._connect() as conn:
            conn.cursor().execute(f"DELETE FROM invoices WHERE id = {p}", (invoice_id,))
        self.log_activity("Deleted invoice", f"Removed invoice {invoice_id}.")

    # ---------- Payments & Promises ----------

    def record_payment(
        self,
        invoice_id: str,
        amount: float,
        mode: str,
        payment_date: str,
        reference: str = "",
    ) -> dict[str, Any]:
        """Atomically record a partial or full payment and update the invoice."""
        amount = round(float(amount), 2)
        if amount <= 0:
            raise ValueError("Payment amount must be greater than 0.")
        p = self._placeholder()
        now = _now_iso()
        with self._connect() as conn:
            inv = self._fetchone(conn, f"SELECT * FROM invoices WHERE id = {p}", (invoice_id,))
            if not inv:
                raise ValueError(f"Invoice {invoice_id} was not found.")
            current_bal = float(inv["outstanding_balance"])
            if current_bal <= 0:
                raise ValueError(f"Invoice {invoice_id} is already settled.")
            if amount > current_bal + 1e-6:
                raise ValueError(f"Payment exceeds the current balance of {current_bal:,.2f}.")

            new_bal = round(max(0.0, current_bal - amount), 2)
            new_paid = round(float(inv["paid_amount"]) + amount, 2)
            actual_paid = payment_date if new_bal == 0 else str(inv.get("actual_paid_date") or "")

            cur = conn.cursor()
            cur.execute(
                f"INSERT INTO payments (invoice_id, amount, mode, payment_date, reference, created_at) VALUES ({','.join([p]*6)})",
                (invoice_id, amount, mode, payment_date, reference.strip(), now),
            )
            cur.execute(
                f"""
                UPDATE invoices
                SET outstanding_balance = {p}, paid_amount = {p}, actual_paid_date = {p}, updated_at = {p}
                WHERE id = {p}
                """,
                (new_bal, new_paid, actual_paid, now, invoice_id),
            )
            if new_bal == 0:
                cur.execute(
                    f"UPDATE promises SET status = 'SETTLED' WHERE invoice_id = {p} AND status = 'ACTIVE'",
                    (invoice_id,),
                )
            cur.execute(
                f"INSERT INTO activity_log (action, details, category, entity_id, created_at) VALUES ({','.join([p]*5)})",
                (
                    f"{'Full' if new_bal == 0 else 'Partial'} payment saved for {invoice_id}",
                    f"{mode} receipt of {amount:,.2f} on {payment_date}. Remaining balance: {new_bal:,.2f}.",
                    "PAYMENT",
                    invoice_id,
                    now,
                ),
            )
            updated = self._fetchone(conn, f"SELECT * FROM invoices WHERE id = {p}", (invoice_id,))
            return updated or inv

    def record_on_account_fifo_payment(
        self,
        customer: str,
        amount: float,
        mode: str,
        payment_date: str,
        reference: str = "",
    ) -> dict[str, Any]:
        """Allocate an on-account customer payment across open invoices in FIFO order."""
        amount = round(float(amount), 2)
        if amount <= 0:
            raise ValueError("Payment amount must be greater than 0.")
        cust_name = str(customer or "").strip()
        if not cust_name:
            raise ValueError("Please select a valid customer.")

        p = self._placeholder()
        now = _now_iso()
        ref_clean = reference.strip()

        with self._connect() as conn:
            open_invs = self._fetchall(
                conn,
                f"""
                SELECT * FROM invoices
                WHERE customer = {p} AND outstanding_balance > 0
                ORDER BY due_date ASC, COALESCE(NULLIF(invoice_date, ''), due_date) ASC, id ASC
                """,
                (cust_name,),
            )
            if not open_invs:
                raise ValueError(f"No open invoices found for {cust_name}.")

            total_open = round(sum(float(inv["outstanding_balance"]) for inv in open_invs), 2)
            if amount > total_open + 1e-6:
                raise ValueError(
                    f"On-account payment ({amount:,.2f}) exceeds {cust_name}'s total open balance ({total_open:,.2f})."
                )

            remaining = amount
            allocations: list[dict[str, Any]] = []
            cur = conn.cursor()

            for inv in open_invs:
                if remaining <= 1e-6:
                    break
                cur_bal = round(float(inv["outstanding_balance"]), 2)
                if cur_bal <= 0:
                    continue
                alloc = round(min(remaining, cur_bal), 2)
                if alloc <= 0:
                    continue
                new_bal = round(max(0.0, cur_bal - alloc), 2)
                new_paid = round(float(inv["paid_amount"]) + alloc, 2)
                actual_paid = payment_date if new_bal == 0 else str(inv.get("actual_paid_date") or "")
                fifo_ref = f"FIFO{' · ' + ref_clean if ref_clean else ''}"

                cur.execute(
                    f"INSERT INTO payments (invoice_id, amount, mode, payment_date, reference, created_at) VALUES ({','.join([p]*6)})",
                    (inv["id"], alloc, mode, payment_date, fifo_ref, now),
                )
                cur.execute(
                    f"""
                    UPDATE invoices
                    SET outstanding_balance = {p}, paid_amount = {p}, actual_paid_date = {p}, updated_at = {p}
                    WHERE id = {p}
                    """,
                    (new_bal, new_paid, actual_paid, now, inv["id"]),
                )
                if new_bal == 0:
                    cur.execute(
                        f"UPDATE promises SET status = 'SETTLED' WHERE invoice_id = {p} AND status = 'ACTIVE'",
                        (inv["id"],),
                    )
                allocations.append(
                    {
                        "invoice_id": inv["id"],
                        "due_date": inv["due_date"],
                        "allocated": alloc,
                        "previous_balance": cur_bal,
                        "remaining_balance": new_bal,
                        "settled": new_bal == 0,
                    }
                )
                remaining = round(remaining - alloc, 2)

            new_cust_open = round(max(0.0, total_open - amount), 2)
            inv_summary = ", ".join(f"{a['invoice_id']} ({a['allocated']:,.0f})" for a in allocations)
            cur.execute(
                f"INSERT INTO activity_log (action, details, category, entity_id, created_at) VALUES ({','.join([p]*5)})",
                (
                    f"On-Account FIFO payment saved for {cust_name}",
                    f"{mode} receipt of {amount:,.2f} applied across {inv_summary}. Customer balance: {new_cust_open:,.2f}.",
                    "PAYMENT",
                    cust_name,
                    now,
                ),
            )
            return {
                "customer": cust_name,
                "total_applied": amount,
                "remaining_customer_balance": new_cust_open,
                "allocations": allocations,
            }

    def list_payments(self, invoice_id: str | None = None) -> list[dict[str, Any]]:
        p = self._placeholder()
        with self._connect() as conn:
            if invoice_id:
                return self._fetchall(
                    conn,
                    f"SELECT * FROM payments WHERE invoice_id = {p} ORDER BY payment_date DESC, id DESC",
                    (invoice_id,),
                )
            return self._fetchall(
                conn,
                """
                SELECT pay.*, inv.customer
                FROM payments pay
                LEFT JOIN invoices inv ON pay.invoice_id = inv.id
                ORDER BY pay.payment_date DESC, pay.id DESC
                """,
            )

    def save_promise(self, invoice_id: str, promise_date: str, note: str = "") -> None:
        if not promise_date:
            raise ValueError("Please select a valid promise date.")
        p = self._placeholder()
        now = _now_iso()
        with self._connect() as conn:
            inv = self._fetchone(conn, f"SELECT * FROM invoices WHERE id = {p}", (invoice_id,))
            if not inv:
                raise ValueError(f"Invoice {invoice_id} was not found.")
            cur = conn.cursor()
            cur.execute(
                f"UPDATE promises SET status = 'REPLACED' WHERE invoice_id = {p} AND status = 'ACTIVE'",
                (invoice_id,),
            )
            cur.execute(
                f"INSERT INTO promises (invoice_id, promise_date, status, note, created_at) VALUES ({','.join([p]*5)})",
                (invoice_id, promise_date, "ACTIVE", note.strip(), now),
            )
            cur.execute(
                f"UPDATE invoices SET promise_date = {p}, updated_at = {p} WHERE id = {p}",
                (promise_date, now, invoice_id),
            )
            cur.execute(
                f"INSERT INTO activity_log (action, details, category, entity_id, created_at) VALUES ({','.join([p]*5)})",
                (
                    f"Promise date saved for {invoice_id}",
                    f"Expected payment date set to {promise_date}. {note.strip()}".strip(),
                    "PROMISE",
                    invoice_id,
                    now,
                ),
            )

    def list_promises(self, invoice_id: str | None = None) -> list[dict[str, Any]]:
        p = self._placeholder()
        with self._connect() as conn:
            if invoice_id:
                return self._fetchall(
                    conn,
                    f"SELECT * FROM promises WHERE invoice_id = {p} ORDER BY id DESC",
                    (invoice_id,),
                )
            return self._fetchall(
                conn,
                """
                SELECT pr.*, inv.customer, inv.outstanding_balance
                FROM promises pr
                LEFT JOIN invoices inv ON pr.invoice_id = inv.id
                ORDER BY pr.id DESC
                """,
            )

    # ---------- Customers ----------

    def update_customer_profile(self, name: str, email: str = "", phone: str = "", notes: str = "") -> None:
        now = _now_iso()
        p = self._placeholder()
        with self._connect() as conn:
            cur = conn.cursor()
            if self.use_postgres:
                cur.execute(
                    f"""
                    INSERT INTO customers (name, contact_email, contact_phone, notes, updated_at)
                    VALUES ({','.join([p]*5)})
                    ON CONFLICT (name) DO UPDATE SET
                        contact_email=EXCLUDED.contact_email,
                        contact_phone=EXCLUDED.contact_phone,
                        notes=EXCLUDED.notes,
                        updated_at=EXCLUDED.updated_at
                    """,
                    (name, email.strip(), phone.strip(), notes.strip(), now),
                )
            else:
                cur.execute(
                    f"""
                    INSERT INTO customers (name, contact_email, contact_phone, notes, updated_at)
                    VALUES ({','.join([p]*5)})
                    ON CONFLICT(name) DO UPDATE SET
                        contact_email=excluded.contact_email,
                        contact_phone=excluded.contact_phone,
                        notes=excluded.notes,
                        updated_at=excluded.updated_at
                    """,
                    (name, email.strip(), phone.strip(), notes.strip(), now),
                )
        self.log_activity("Updated customer profile", f"Saved contact details/notes for {name}.")

    def list_customers(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            return self._fetchall(conn, "SELECT * FROM customers ORDER BY name ASC")

    # ---------- Historical ML Outcomes ----------

    def save_historical_outcomes(self, rows: list[dict[str, Any]], dataset_name: str = "uploaded") -> int:
        now = _now_iso()
        p = self._placeholder()
        with self._connect() as conn:
            cur = conn.cursor()
            for r in rows:
                cur.execute(
                    f"""
                    INSERT INTO historical_outcomes (
                        invoice_id, customer, amount, due_date, invoice_date,
                        avg_past_delay_days, usual_order_size, actual_paid_date,
                        payment_delay_days, is_late, dataset_name, created_at
                    ) VALUES ({','.join([p]*12)})
                    """,
                    (
                        str(r["invoice_id"]),
                        str(r["customer"]),
                        float(r["amount"]),
                        str(r["due_date"]),
                        str(r.get("invoice_date") or ""),
                        float(r["avg_past_delay_days"]) if r.get("avg_past_delay_days") not in (None, "") else None,
                        float(r["usual_order_size"]) if r.get("usual_order_size") not in (None, "") else None,
                        str(r.get("actual_paid_date") or ""),
                        float(r["payment_delay_days"]) if r.get("payment_delay_days") not in (None, "") else None,
                        int(r["is_late"]),
                        dataset_name,
                        now,
                    ),
                )
        self.log_activity("Imported historical ML dataset", f"Added {len(rows)} labeled records from {dataset_name}.")
        return len(rows)

    def list_historical_outcomes(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            return self._fetchall(conn, "SELECT * FROM historical_outcomes ORDER BY id ASC")

    def clear_historical_outcomes(self) -> None:
        with self._connect() as conn:
            conn.cursor().execute("DELETE FROM historical_outcomes")
        self.log_activity("Cleared historical ML dataset", "Removed uploaded historical training records.")

    # ---------- Activity Log & Settings ----------

    def log_activity(
        self,
        action: str,
        details: str = "",
        *,
        category: str = "GENERAL",
        entity_id: str = "",
    ) -> None:
        now = _now_iso()
        p = self._placeholder()
        with self._connect() as conn:
            conn.cursor().execute(
                f"INSERT INTO activity_log (action, details, category, entity_id, created_at) VALUES ({p}, {p}, {p}, {p}, {p})",
                (action, details, category.upper(), entity_id, now),
            )

    def list_activity(self, limit: int = 50, *, category: str | None = None) -> list[dict[str, Any]]:
        p = self._placeholder()
        with self._connect() as conn:
            if category and category.upper() != "ALL":
                return self._fetchall(
                    conn,
                    f"SELECT * FROM activity_log WHERE UPPER(COALESCE(category, 'GENERAL')) = {p} ORDER BY id DESC LIMIT {p}",
                    (category.upper(), int(limit)),
                )
            return self._fetchall(
                conn,
                f"SELECT * FROM activity_log ORDER BY id DESC LIMIT {p}",
                (int(limit),),
            )

    def get_settings(self) -> dict[str, str]:
        result = dict(DEFAULT_SETTINGS)
        with self._connect() as conn:
            for row in self._fetchall(conn, "SELECT key, value FROM settings"):
                result[row["key"]] = row["value"]
        return result

    def update_setting(self, key: str, value: str) -> None:
        now = _now_iso()
        p = self._placeholder()
        with self._connect() as conn:
            cur = conn.cursor()
            if self.use_postgres:
                cur.execute(
                    f"""
                    INSERT INTO settings (key, value, updated_at) VALUES ({p}, {p}, {p})
                    ON CONFLICT (key) DO UPDATE SET value=EXCLUDED.value, updated_at=EXCLUDED.updated_at
                    """,
                    (key, str(value), now),
                )
            else:
                cur.execute(
                    f"""
                    INSERT INTO settings (key, value, updated_at) VALUES ({p}, {p}, {p})
                    ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                    """,
                    (key, str(value), now),
                )

    # ---------- Feedback ----------

    def add_feedback(
        self,
        rating: int,
        category: str,
        comment: str = "",
        *,
        is_anonymous: bool = True,
        submitted_by: str = "",
    ) -> dict[str, Any]:
        """Validate and persist a user feedback entry."""
        rating_int = int(rating)
        if rating_int < 1 or rating_int > 5:
            raise ValueError("Rating must be between 1 and 5 stars.")
        cat = str(category or "").strip() or "Overall Experience"
        comment_clean = str(comment or "").strip()
        anon_flag = 1 if is_anonymous else 0
        author = "Anonymous" if anon_flag else (str(submitted_by or "").strip() or "Team Member")
        now = _now_iso()
        p = self._placeholder()
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                f"""
                INSERT INTO feedback (created_at, rating, category, comment, is_anonymous, submitted_by)
                VALUES ({','.join([p]*6)})
                """,
                (now, rating_int, cat, comment_clean, anon_flag, author),
            )
            cur.execute(
                f"INSERT INTO activity_log (action, details, category, entity_id, created_at) VALUES ({','.join([p]*5)})",
                ("Submitted user feedback", f"{rating_int}/5 stars on {cat}", "FEEDBACK", cat, now),
            )
            latest = self._fetchone(conn, "SELECT * FROM feedback ORDER BY id DESC LIMIT 1")
            return latest or {
                "created_at": now,
                "rating": rating_int,
                "category": cat,
                "comment": comment_clean,
                "is_anonymous": anon_flag,
                "submitted_by": author,
            }

    def list_feedback(self, limit: int = 100) -> list[dict[str, Any]]:
        p = self._placeholder()
        with self._connect() as conn:
            return self._fetchall(conn, f"SELECT * FROM feedback ORDER BY id DESC LIMIT {p}", (int(limit),))

    def get_feedback_summary(self) -> dict[str, Any]:
        """Compute live feedback summary stats and star distribution from SQLite."""
        rows = self.list_feedback(limit=500)
        total = len(rows)
        if total == 0:
            return {
                "total_count": 0,
                "average_rating": 0.0,
                "positive_count": 0,
                "positive_pct": 0.0,
                "distribution": [{"stars": s, "count": 0, "pct": 0.0} for s in range(5, 0, -1)],
                "recent_comments": [],
            }

        ratings = [int(r["rating"]) for r in rows]
        avg = round(sum(ratings) / total, 1)
        pos_cnt = sum(1 for r in ratings if r >= 4)
        pos_pct = round(pos_cnt / total * 100.0, 1)
        dist = []
        for star in range(5, 0, -1):
            cnt = sum(1 for r in ratings if r == star)
            dist.append({"stars": star, "count": cnt, "pct": round(cnt / total * 100.0, 1)})

        recent_comments = []
        for r in rows:
            txt = str(r.get("comment") or "").strip()
            if not txt:
                continue
            anon = bool(int(r.get("is_anonymous") if r.get("is_anonymous") is not None else 1))
            recent_comments.append(
                {
                    "id": r.get("id"),
                    "created_at": r.get("created_at", ""),
                    "rating": int(r["rating"]),
                    "category": str(r.get("category") or "Overall Experience"),
                    "comment": txt,
                    "author": "Anonymous" if anon else (str(r.get("submitted_by") or "").strip() or "Team Member"),
                }
            )
            if len(recent_comments) >= 3:
                break

        return {
            "total_count": total,
            "average_rating": avg,
            "positive_count": pos_cnt,
            "positive_pct": pos_pct,
            "distribution": dist,
            "recent_comments": recent_comments,
        }

    # ---------- Backup & Restore ----------

    def export_backup_json(self) -> str:
        payload = {
            "exported_at": _now_iso(),
            "app": "FinSight RiskTag",
            "invoices": self.list_invoices(),
            "customers": self.list_customers(),
            "payments": self.list_payments(),
            "promises": self.list_promises(),
            "settings": self.get_settings(),
            "historical_outcomes": self.list_historical_outcomes(),
            "activity_log": self.list_activity(limit=200),
        }
        return json.dumps(payload, indent=2, ensure_ascii=False)

    def read_sqlite_bytes(self) -> bytes | None:
        if self.use_postgres or not self.db_path.is_file():
            return None
        return self.db_path.read_bytes()

    def restore_backup_json(self, json_text: str) -> dict[str, int]:
        """Validate and atomically restore a full FinSight JSON backup."""
        try:
            payload = json.loads(json_text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON backup file: {exc}") from exc

        if not isinstance(payload, dict) or payload.get("app") != "FinSight RiskTag":
            raise ValueError("This file is not a valid FinSight RiskTag JSON backup.")

        invoices = payload.get("invoices", [])
        customers = payload.get("customers", [])
        payments = payload.get("payments", [])
        promises = payload.get("promises", [])
        settings = payload.get("settings", {})
        historical = payload.get("historical_outcomes", [])
        activity = payload.get("activity_log", [])

        if not isinstance(invoices, list):
            raise ValueError("Backup 'invoices' section must be a list.")

        now = _now_iso()
        p = self._placeholder()

        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute("DELETE FROM payments")
            cur.execute("DELETE FROM promises")
            cur.execute("DELETE FROM invoices")
            cur.execute("DELETE FROM customers")
            cur.execute("DELETE FROM historical_outcomes")
            cur.execute("DELETE FROM activity_log")

            for c in customers:
                cur.execute(
                    f"INSERT INTO customers (name, contact_email, contact_phone, notes, updated_at) VALUES ({','.join([p]*5)})",
                    (
                        str(c["name"]),
                        str(c.get("contact_email") or ""),
                        str(c.get("contact_phone") or ""),
                        str(c.get("notes") or ""),
                        str(c.get("updated_at") or now),
                    ),
                )

            seen_custs = {str(c["name"]) for c in customers}
            for inv in invoices:
                cname = str(inv["customer"])
                if cname not in seen_custs:
                    cur.execute(
                        f"INSERT INTO customers (name, updated_at) VALUES ({p}, {p})",
                        (cname, now),
                    )
                    seen_custs.add(cname)
                cur.execute(
                    f"""
                    INSERT INTO invoices (
                        id, customer, amount, outstanding_balance, due_date, invoice_date,
                        avg_past_delay_days, usual_order_size, promise_date, paid_amount,
                        actual_paid_date, source, notes, created_at, updated_at
                    ) VALUES ({','.join([p]*15)})
                    """,
                    (
                        str(inv["id"]),
                        cname,
                        float(inv["amount"]),
                        float(inv["outstanding_balance"]),
                        str(inv["due_date"]),
                        str(inv.get("invoice_date") or ""),
                        float(inv["avg_past_delay_days"]) if inv.get("avg_past_delay_days") not in (None, "") else None,
                        float(inv["usual_order_size"]) if inv.get("usual_order_size") not in (None, "") else None,
                        str(inv.get("promise_date") or ""),
                        float(inv.get("paid_amount") or 0.0),
                        str(inv.get("actual_paid_date") or ""),
                        str(inv.get("source") or "restored"),
                        str(inv.get("notes") or ""),
                        str(inv.get("created_at") or now),
                        str(inv.get("updated_at") or now),
                    ),
                )

            valid_inv_ids = {str(inv["id"]) for inv in invoices}
            pay_count = 0
            for pay in payments:
                if str(pay.get("invoice_id")) not in valid_inv_ids:
                    continue
                cur.execute(
                    f"INSERT INTO payments (invoice_id, amount, mode, payment_date, reference, created_at) VALUES ({','.join([p]*6)})",
                    (
                        str(pay["invoice_id"]),
                        float(pay["amount"]),
                        str(pay.get("mode") or "UPI"),
                        str(pay["payment_date"]),
                        str(pay.get("reference") or ""),
                        str(pay.get("created_at") or now),
                    ),
                )
                pay_count += 1

            prom_count = 0
            for pr in promises:
                if str(pr.get("invoice_id")) not in valid_inv_ids:
                    continue
                cur.execute(
                    f"INSERT INTO promises (invoice_id, promise_date, status, note, created_at) VALUES ({','.join([p]*5)})",
                    (
                        str(pr["invoice_id"]),
                        str(pr["promise_date"]),
                        str(pr.get("status") or "ACTIVE"),
                        str(pr.get("note") or ""),
                        str(pr.get("created_at") or now),
                    ),
                )
                prom_count += 1

            for h in historical:
                cur.execute(
                    f"""
                    INSERT INTO historical_outcomes (
                        invoice_id, customer, amount, due_date, invoice_date,
                        avg_past_delay_days, usual_order_size, actual_paid_date,
                        payment_delay_days, is_late, dataset_name, created_at
                    ) VALUES ({','.join([p]*12)})
                    """,
                    (
                        str(h["invoice_id"]),
                        str(h["customer"]),
                        float(h["amount"]),
                        str(h["due_date"]),
                        str(h.get("invoice_date") or ""),
                        float(h["avg_past_delay_days"]) if h.get("avg_past_delay_days") not in (None, "") else None,
                        float(h["usual_order_size"]) if h.get("usual_order_size") not in (None, "") else None,
                        str(h.get("actual_paid_date") or ""),
                        float(h["payment_delay_days"]) if h.get("payment_delay_days") not in (None, "") else None,
                        int(h["is_late"]),
                        str(h.get("dataset_name") or "restored"),
                        str(h.get("created_at") or now),
                    ),
                )

            if isinstance(settings, dict):
                for k, v in settings.items():
                    if self.use_postgres:
                        cur.execute(
                            f"""
                            INSERT INTO settings (key, value, updated_at) VALUES ({p}, {p}, {p})
                            ON CONFLICT (key) DO UPDATE SET value=EXCLUDED.value, updated_at=EXCLUDED.updated_at
                            """,
                            (str(k), str(v), now),
                        )
                    else:
                        cur.execute(
                            f"""
                            INSERT INTO settings (key, value, updated_at) VALUES ({p}, {p}, {p})
                            ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                            """,
                            (str(k), str(v), now),
                        )

            for act in reversed(activity):
                cur.execute(
                    f"INSERT INTO activity_log (action, details, created_at) VALUES ({p}, {p}, {p})",
                    (str(act.get("action") or ""), str(act.get("details") or ""), str(act.get("created_at") or now)),
                )
            cur.execute(
                f"INSERT INTO activity_log (action, details, created_at) VALUES ({p}, {p}, {p})",
                ("Restored JSON backup", f"Restored {len(invoices)} invoice(s), {pay_count} payment(s), {prom_count} promise(s).", now),
            )

        return {
            "invoices": len(invoices),
            "payments": pay_count,
            "promises": prom_count,
            "historical_outcomes": len(historical),
        }
