"""Shared configuration, theme constants, sample dataset, and formatting helpers."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any

APP_NAME = "FinSight RiskTag"
APP_TAGLINE = "Smart B2B Payment Risk & Promise Tracker"
APP_VERSION = "2.0.0"

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = ROOT_DIR / "data" / "finsight_risktag.db"
MAX_UPLOAD_SIZE_MB = 10
MAX_UPLOAD_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024

# Design palette: premium dark navy & electric blue fintech theme
THEME = {
    "bg_deep": "#070e1a",
    "bg_surface": "#0d1829",
    "bg_card": "#112036",
    "bg_card_hover": "#162a47",
    "border": "#1f3454",
    "border_subtle": "#172842",
    "navy": "#0b172a",
    "blue": "#3b82f6",
    "blue_light": "#60a5fa",
    "cyan": "#38bdf8",
    "text": "#e6edf7",
    "text_muted": "#94a3b8",
    "text_dim": "#64748b",
    "red": "#ef4444",
    "red_bg": "rgba(239, 68, 68, 0.14)",
    "amber": "#f59e0b",
    "amber_bg": "rgba(245, 158, 11, 0.14)",
    "green": "#10b981",
    "green_bg": "rgba(16, 185, 129, 0.14)",
    "purple": "#8b5cf6",
}

REQUIRED_COLUMNS = [
    "Invoice ID",
    "Customer",
    "Amount",
    "Due Date",
    "Outstanding Balance",
]

EXPORT_HEADERS = [
    "Invoice ID",
    "Customer",
    "Amount",
    "Due Date",
    "Outstanding Balance",
    "Invoice Date",
    "Avg Past Delay Days",
    "Usual Order Size",
    "Promise Date",
    "Paid Amount",
    "Remaining Balance",
    "Updated Risk Tag",
    "Risk Tier",
    "Demo Risk Score",
    "Due Date Status",
    "Actual Paid Date",
    "Notes",
]

COLUMN_ALIASES: dict[str, str] = {
    "invoice id": "id",
    "invoice_id": "id",
    "invoice no": "id",
    "inv id": "id",
    "customer": "customer",
    "party": "customer",
    "party name": "customer",
    "client": "customer",
    "amount": "amount",
    "invoice amount": "amount",
    "due date": "due_date",
    "due_date": "due_date",
    "outstanding balance": "outstanding_balance",
    "outstanding_balance": "outstanding_balance",
    "balance": "outstanding_balance",
    "remaining balance": "outstanding_balance",
    "invoice date": "invoice_date",
    "invoice_date": "invoice_date",
    "avg past delay days": "avg_past_delay_days",
    "avg_past_delay_days": "avg_past_delay_days",
    "avg delay": "avg_past_delay_days",
    "usual order size": "usual_order_size",
    "usual_order_size": "usual_order_size",
    "promise date": "promise_date",
    "promise_date": "promise_date",
    "actual paid date": "actual_paid_date",
    "actual_paid_date": "actual_paid_date",
    "payment date": "actual_paid_date",
    "settled date": "actual_paid_date",
    "payment delay days": "payment_delay_days",
    "payment_delay_days": "payment_delay_days",
    "delay days": "payment_delay_days",
    "is late": "is_late",
    "is_late": "is_late",
    "late": "is_late",
    "notes": "notes",
}

# Exact sample dataset preserved from original index.html (19 invoices)
DEMO_ROWS: list[tuple[Any, ...]] = [
    ("INV-104", "Party A", 80000, "2026-12-24", 80000, "2026-11-24", 9, 44000),
    ("INV-108", "Party E", 72000, "2026-12-22", 72000, "2026-11-22", 12, 42000),
    ("INV-105", "Party B", 45000, "2026-12-26", 45000, "2026-12-01", 4, 45000),
    ("INV-109", "Party F", 38000, "2026-12-29", 38000, "2026-12-04", 5, 38000),
    ("INV-106", "Party C", 25000, "2026-12-30", 25000, "2026-12-05", 1, 25000),
    ("INV-107", "Party D", 62000, "2026-12-31", 62000, "2026-12-06", 0, 62000),
    ("INV-110", "Party G", 18000, "2027-01-12", 18000, "2026-12-12", 1, 18000),
    ("INV-111", "Party H", 32000, "2027-01-14", 32000, "2026-12-14", 2, 32000),
    ("INV-112", "Party I", 54000, "2027-01-16", 54000, "2026-12-16", 1, 54000),
    ("INV-113", "Party J", 27000, "2027-01-18", 27000, "2026-12-18", 0, 27000),
    ("INV-114", "Party K", 41000, "2027-01-20", 41000, "2026-12-20", 2, 41000),
    ("INV-115", "Party L", 23000, "2027-01-22", 23000, "2026-12-22", 1, 23000),
    ("INV-116", "Party M", 36000, "2027-01-24", 36000, "2026-12-24", 0, 36000),
    ("INV-117", "Party N", 48000, "2027-01-26", 48000, "2026-12-26", 2, 48000),
    ("INV-118", "Party O", 19000, "2027-01-28", 19000, "2026-12-28", 1, 19000),
    ("INV-119", "Party P", 67000, "2027-01-30", 67000, "2026-12-30", 0, 67000),
    ("INV-120", "Party Q", 29000, "2027-02-01", 29000, "2027-01-01", 1, 29000),
    ("INV-121", "Party R", 52000, "2027-02-03", 52000, "2027-01-03", 2, 52000),
    ("INV-122", "Party S", 33000, "2027-02-05", 33000, "2027-01-05", 0, 33000),
]

PAYMENT_MODES = ["UPI", "NEFT", "RTGS", "IMPS", "Bank Transfer", "Cheque", "Cash"]

DEFAULT_SETTINGS = {
    "high_risk_threshold": "55",
    "watch_risk_threshold": "20",
    "reminder_window_days": "7",
    "currency_symbol": "₹",
    "company_name": "FinSight RiskTag",
    "theme_mode": "dark",
    "workspace_mode": "all",
}


def demo_invoice_dicts() -> list[dict[str, Any]]:
    """Return the original 19 demo invoices as structured dicts."""
    records = []
    for row in DEMO_ROWS:
        inv_id, customer, amount, due, balance, inv_date, avg_delay, usual_size = row
        records.append(
            {
                "id": inv_id,
                "customer": customer,
                "amount": float(amount),
                "outstanding_balance": float(balance),
                "due_date": due,
                "invoice_date": inv_date,
                "avg_past_delay_days": float(avg_delay),
                "usual_order_size": float(usual_size),
                "promise_date": "",
                "paid_amount": max(0.0, float(amount) - float(balance)),
                "actual_paid_date": "",
                "source": "demo",
                "notes": "",
            }
        )
    return records


def format_inr(value: float | int | None, symbol: str = "₹") -> str:
    """Format a number in the Indian numbering system (e.g., ₹1,20,000)."""
    try:
        num = float(value or 0)
    except (TypeError, ValueError):
        return f"{symbol}0"
    neg = num < 0
    num = abs(num)
    if num == int(num):
        int_part = str(int(num))
        dec_part = ""
    else:
        int_part, dec_part = f"{num:.2f}".split(".")
        dec_part = f".{dec_part.rstrip('0')}" if dec_part.rstrip("0") else ""

    if len(int_part) > 3:
        last3 = int_part[-3:]
        rest = int_part[:-3]
        groups = []
        while len(rest) > 2:
            groups.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.insert(0, rest)
        formatted = ",".join(groups) + "," + last3
    else:
        formatted = int_part

    sign = "-" if neg else ""
    return f"{sign}{symbol}{formatted}{dec_part}"


def format_date_display(iso_str: str | None) -> str:
    """Format ISO date YYYY-MM-DD as '24 Dec 2026'."""
    if not iso_str:
        return "—"
    try:
        dt = datetime.strptime(str(iso_str)[:10], "%Y-%m-%d").date()
        return dt.strftime("%d %b %Y")
    except ValueError:
        return str(iso_str)


def days_until(iso_str: str | None, reference: date | None = None) -> int | None:
    """Return signed days from reference (default today) to due date."""
    if not iso_str:
        return None
    try:
        due = datetime.strptime(str(iso_str)[:10], "%Y-%m-%d").date()
    except ValueError:
        return None
    ref = reference or date.today()
    return (due - ref).days
