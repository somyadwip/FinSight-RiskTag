"""Secure CSV parsing, validation, duplicate detection, and export utilities."""

from __future__ import annotations

import csv
import io
import math
import re
from datetime import datetime
from typing import Any

from finsight.config import (
    COLUMN_ALIASES,
    DEMO_ROWS,
    EXPORT_HEADERS,
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_SIZE_MB,
    REQUIRED_COLUMNS,
    format_inr,
)

CURRENCY_STRIP_RE = re.compile(r"(?:₹|INR|Rs\.?)", re.IGNORECASE)
COMMA_GROUP_RE = re.compile(r"^-?(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})*,\d{3})(?:\.\d{1,2})?$")
NUM_RE = re.compile(r"^-?\d+(?:\.\d{1,2})?$")
ISO_RE = re.compile(r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})$")
DMY_RE = re.compile(r"^(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})$")


class CSVValidationError(ValueError):
    """Structured CSV validation error with optional missing columns list."""

    def __init__(self, message: str, missing_columns: list[str] | None = None, row_errors: list[str] | None = None):
        super().__init__(message)
        self.missing_columns = missing_columns or []
        self.row_errors = row_errors or []


def normalize_header(value: Any) -> str:
    return str(value or "").replace("\ufeff", "").strip().lower()


def parse_money(value: Any) -> float:
    text = CURRENCY_STRIP_RE.sub("", str(value if value is not None else "").strip())
    text = re.sub(r"\s+", "", text)
    if not text:
        return math.nan
    if text.startswith("(") and text.endswith(")"):
        text = "-" + text[1:-1]
    if "," in text and not COMMA_GROUP_RE.match(text):
        return math.nan
    text = text.replace(",", "")
    if not NUM_RE.match(text):
        return math.nan
    try:
        num = float(text)
    except ValueError:
        return math.nan
    return num if math.isfinite(num) else math.nan


def parse_date_iso(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    m = ISO_RE.match(text)
    if m:
        iso = f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
        return iso if _valid_iso(iso) else ""
    m = DMY_RE.match(text)
    if m:
        year = f"20{m.group(3)}" if len(m.group(3)) == 2 else m.group(3)
        iso = f"{year}-{int(m.group(2)):02d}-{int(m.group(1)):02d}"
        return iso if _valid_iso(iso) else ""
    for fmt in ("%d %b %Y", "%d %B %Y", "%b %d, %Y", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(text, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return ""


def _valid_iso(iso: str) -> bool:
    try:
        datetime.strptime(iso, "%Y-%m-%d")
        return True
    except ValueError:
        return False


def _parse_optional_number(value: Any, label: str, row_num: int) -> float | None:
    raw = str(value if value is not None else "").strip()
    if not raw:
        return None
    cleaned = raw.replace(",", "")
    try:
        num = float(cleaned)
    except ValueError as exc:
        raise CSVValidationError(f"Row {row_num}: {label} must be a non-negative number.") from exc
    if not math.isfinite(num) or num < 0:
        raise CSVValidationError(f"Row {row_num}: {label} must be a non-negative number.")
    return num


def _decode_csv_bytes(raw: bytes | str) -> str:
    if isinstance(raw, str):
        return raw
    if len(raw) > MAX_UPLOAD_BYTES:
        raise CSVValidationError(f"File exceeds the maximum allowed size of {MAX_UPLOAD_SIZE_MB} MB.")
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    raise CSVValidationError("Could not decode the CSV file. Save it as UTF-8 and try again.")


def _align_currency_row(cells: list[str], headers: list[str]) -> list[str]:
    if len(cells) == len(headers):
        return cells
    extra = len(cells) - len(headers)
    if extra < 0:
        raise CSVValidationError("Row has fewer columns than the CSV header.")
    # Find canonical positions for currency columns
    currency_cols = [
        idx
        for idx, h in enumerate(headers)
        if COLUMN_ALIASES.get(h) in ("amount", "outstanding_balance", "usual_order_size")
    ]
    if not currency_cols or extra > 6:
        raise CSVValidationError("Row has more values than the CSV header. Quote values containing commas.")

    def _distributions(idx: int, remaining: int, alloc: list[int]) -> list[list[int]]:
        if idx == len(currency_cols) - 1:
            return [alloc + [remaining]]
        out = []
        for take in range(remaining + 1):
            out.extend(_distributions(idx + 1, remaining - take, alloc + [take]))
        return out

    amt_idx = next((i for i, h in enumerate(headers) if COLUMN_ALIASES.get(h) == "amount"), -1)
    bal_idx = next((i for i, h in enumerate(headers) if COLUMN_ALIASES.get(h) == "outstanding_balance"), -1)
    due_idx = next((i for i, h in enumerate(headers) if COLUMN_ALIASES.get(h) == "due_date"), -1)
    usual_idx = next((i for i, h in enumerate(headers) if COLUMN_ALIASES.get(h) == "usual_order_size"), -1)

    for dist in _distributions(0, extra, []):
        cursor = 0
        aligned: list[str] = []
        for col in range(len(headers)):
            pos = currency_cols.index(col) if col in currency_cols else -1
            width = 1 + (dist[pos] if pos >= 0 else 0)
            if cursor + width > len(cells):
                aligned = []
                break
            aligned.append(",".join(cells[cursor : cursor + width]).strip())
            cursor += width
        if len(aligned) != len(headers) or cursor != len(cells):
            continue
        amt = parse_money(aligned[amt_idx]) if amt_idx >= 0 else math.nan
        bal = parse_money(aligned[bal_idx]) if bal_idx >= 0 else math.nan
        due = parse_date_iso(aligned[due_idx]) if due_idx >= 0 else ""
        usual_ok = True
        if usual_idx >= 0 and aligned[usual_idx].strip():
            usual_ok = math.isfinite(parse_money(aligned[usual_idx]))
        if math.isfinite(amt) and math.isfinite(bal) and due and usual_ok:
            return aligned
    raise CSVValidationError(
        'Could not match comma-separated currency amounts to columns. Quote values such as "₹1,20,000".'
    )


def parse_and_validate_invoices_csv(
    raw: bytes | str,
    *,
    filename: str = "upload.csv",
    existing_ids_lower: set[str] | None = None,
) -> dict[str, Any]:
    """Validate and parse an uploaded invoice CSV file.

    Returns dict with keys: records, warnings, duplicate_in_db, total_rows.
    Raises CSVValidationError on schema or row validation failures.
    """
    if filename and not filename.lower().endswith(".csv"):
        raise CSVValidationError("Please upload a file with a .csv extension.")

    text = _decode_csv_bytes(raw)
    if not text.strip():
        raise CSVValidationError("The selected CSV file is empty.")

    try:
        rows = [
            [cell.strip() for cell in r]
            for r in csv.reader(io.StringIO(text))
            if any(str(cell).strip() for cell in r)
        ]
    except csv.Error as exc:
        raise CSVValidationError(f"Malformed CSV formatting: {exc}") from exc

    if not rows:
        raise CSVValidationError("The selected CSV file contains no data.")

    norm_headers = [normalize_header(h) for h in rows[0]]
    seen_headers: set[str] = set()
    dup_headers: list[str] = []
    for h in norm_headers:
        if h in seen_headers:
            dup_headers.append(h)
        seen_headers.add(h)
    if dup_headers:
        raise CSVValidationError(f"Duplicate column header found: {dup_headers[0]}.")

    mapped_keys = {COLUMN_ALIASES[h] for h in norm_headers if h in COLUMN_ALIASES}
    required_key_map = [
        ("Invoice ID", "id"),
        ("Customer", "customer"),
        ("Amount", "amount"),
        ("Due Date", "due_date"),
        ("Outstanding Balance", "outstanding_balance"),
    ]
    missing = [label for label, key in required_key_map if key not in mapped_keys]
    if missing:
        raise CSVValidationError(
            "The CSV header row does not include every required column.",
            missing_columns=missing,
        )

    if len(rows) < 2:
        raise CSVValidationError("The CSV has valid headers but contains no invoice rows.")

    parsed: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    row_errors: list[str] = []
    warnings: list[str] = []
    duplicate_in_db: list[str] = []
    existing_lower = existing_ids_lower or set()

    for idx, raw_row in enumerate(rows[1:]):
        row_num = idx + 2
        try:
            cells = _align_currency_row(raw_row, norm_headers)
        except CSVValidationError as exc:
            row_errors.append(f"Row {row_num}: {exc}")
            continue

        rec: dict[str, Any] = {}
        for col_idx, header in enumerate(norm_headers):
            canonical = COLUMN_ALIASES.get(header)
            if canonical:
                rec[canonical] = cells[col_idx] if col_idx < len(cells) else ""

        inv_id = str(rec.get("id") or "").strip()
        customer = str(rec.get("customer") or "").strip()
        amount = parse_money(rec.get("amount"))
        balance = parse_money(rec.get("outstanding_balance"))
        due_date = parse_date_iso(rec.get("due_date"))

        if not inv_id:
            row_errors.append(f"Row {row_num}: Invoice ID cannot be blank.")
            continue
        if not customer:
            row_errors.append(f"Row {row_num}: Customer cannot be blank.")
            continue
        if not math.isfinite(amount) or amount <= 0:
            row_errors.append(f"Row {row_num}: Amount must be a positive number (got '{rec.get('amount')}').")
            continue
        if not math.isfinite(balance) or balance < 0 or balance > amount + 1e-6:
            row_errors.append(
                f"Row {row_num}: Outstanding Balance must be from ₹0 to the invoice Amount ({format_inr(amount)})."
            )
            continue
        balance = min(balance, amount)
        if not due_date:
            row_errors.append(f"Row {row_num}: Due Date is missing or invalid (got '{rec.get('due_date')}').")
            continue

        id_key = inv_id.lower()
        if id_key in seen_ids:
            row_errors.append(f'Row {row_num}: Duplicate Invoice ID "{inv_id}" inside the uploaded CSV.')
            continue
        seen_ids.add(id_key)

        if id_key in existing_lower:
            duplicate_in_db.append(inv_id)

        inv_date_raw = str(rec.get("invoice_date") or "").strip()
        invoice_date = parse_date_iso(inv_date_raw) if inv_date_raw else ""
        if inv_date_raw and not invoice_date:
            row_errors.append(f"Row {row_num}: Invoice Date is invalid (got '{inv_date_raw}').")
            continue

        promise_raw = str(rec.get("promise_date") or "").strip()
        promise_date = parse_date_iso(promise_raw) if promise_raw else ""
        if promise_raw and not promise_date:
            warnings.append(f"Row {row_num}: Ignored unparseable Promise Date '{promise_raw}'.")

        actual_raw = str(rec.get("actual_paid_date") or "").strip()
        actual_paid_date = parse_date_iso(actual_raw) if actual_raw else ""
        if actual_raw and not actual_paid_date:
            warnings.append(f"Row {row_num}: Ignored unparseable Actual Paid Date '{actual_raw}'.")

        try:
            avg_delay = _parse_optional_number(rec.get("avg_past_delay_days"), "Avg Past Delay Days", row_num)
        except CSVValidationError as exc:
            row_errors.append(str(exc))
            continue

        usual_raw = str(rec.get("usual_order_size") or "").strip()
        usual_size: float | None = None
        if usual_raw:
            u_val = parse_money(usual_raw)
            if not math.isfinite(u_val) or u_val <= 0:
                row_errors.append(f"Row {row_num}: Usual Order Size must be a positive amount.")
                continue
            usual_size = u_val

        parsed.append(
            {
                "id": inv_id,
                "customer": customer,
                "amount": round(amount, 2),
                "outstanding_balance": round(balance, 2),
                "due_date": due_date,
                "invoice_date": invoice_date,
                "avg_past_delay_days": avg_delay,
                "usual_order_size": round(usual_size, 2) if usual_size is not None else None,
                "promise_date": promise_date,
                "paid_amount": round(max(0.0, amount - balance), 2),
                "actual_paid_date": actual_paid_date,
                "source": "upload",
                "notes": str(rec.get("notes") or "").strip(),
            }
        )

    if row_errors:
        preview = row_errors[:8]
        extra_msg = f" (and {len(row_errors) - 8} more error(s))" if len(row_errors) > 8 else ""
        raise CSVValidationError(
            f"Found {len(row_errors)} validation error(s) in the CSV{extra_msg}. Fix the rows and upload again.",
            row_errors=preview,
        )

    return {
        "records": parsed,
        "warnings": warnings,
        "duplicate_in_db": duplicate_in_db,
        "total_rows": len(parsed),
    }


def parse_historical_outcomes_csv(raw: bytes | str, filename: str = "historical.csv") -> list[dict[str, Any]]:
    """Parse a historical settled-invoice CSV with genuine outcomes for ML training.

    Requires Invoice ID, Customer, Amount, Due Date, and at least one outcome column:
      - Actual Paid Date, OR
      - Payment Delay Days, OR
      - Is Late (0/1, yes/no, true/false, late/on-time)
    """
    if filename and not filename.lower().endswith(".csv"):
        raise CSVValidationError("Please upload a .csv file for historical training data.")
    text = _decode_csv_bytes(raw)
    if not text.strip():
        raise CSVValidationError("The historical CSV file is empty.")

    rows = [
        [c.strip() for c in r]
        for r in csv.reader(io.StringIO(text))
        if any(str(c).strip() for c in r)
    ]
    if len(rows) < 2:
        raise CSVValidationError("Historical CSV must include a header row and at least one data row.")

    norm_headers = [normalize_header(h) for h in rows[0]]
    mapped_keys = {COLUMN_ALIASES[h] for h in norm_headers if h in COLUMN_ALIASES}
    missing = [k for k in ("id", "customer", "amount", "due_date") if k not in mapped_keys]
    if missing:
        raise CSVValidationError(
            "Historical CSV is missing required columns.",
            missing_columns=["Invoice ID", "Customer", "Amount", "Due Date"],
        )
    if not any(k in mapped_keys for k in ("actual_paid_date", "payment_delay_days", "is_late")):
        raise CSVValidationError(
            "Historical CSV must include at least one real outcome column: "
            "'Actual Paid Date', 'Payment Delay Days', or 'Is Late'."
        )

    parsed: list[dict[str, Any]] = []
    errors: list[str] = []
    for idx, cells in enumerate(rows[1:]):
        row_num = idx + 2
        if len(cells) < len(norm_headers):
            cells = cells + [""] * (len(norm_headers) - len(cells))
        rec: dict[str, Any] = {}
        for col_i, h in enumerate(norm_headers):
            key = COLUMN_ALIASES.get(h)
            if key:
                rec[key] = cells[col_i]

        inv_id = str(rec.get("id") or "").strip()
        customer = str(rec.get("customer") or "").strip()
        amount = parse_money(rec.get("amount"))
        due_date = parse_date_iso(rec.get("due_date"))
        if not inv_id or not customer or not math.isfinite(amount) or amount <= 0 or not due_date:
            errors.append(f"Row {row_num}: invalid Invoice ID, Customer, Amount, or Due Date.")
            continue

        inv_date = parse_date_iso(rec.get("invoice_date")) if rec.get("invoice_date") else ""
        actual_paid = parse_date_iso(rec.get("actual_paid_date")) if rec.get("actual_paid_date") else ""
        delay_days: float | None = None
        raw_delay = str(rec.get("payment_delay_days") or "").strip()
        if raw_delay:
            try:
                delay_days = float(raw_delay.replace(",", ""))
            except ValueError:
                errors.append(f"Row {row_num}: invalid Payment Delay Days '{raw_delay}'.")
                continue
        elif actual_paid:
            d_due = datetime.strptime(due_date, "%Y-%m-%d").date()
            d_paid = datetime.strptime(actual_paid, "%Y-%m-%d").date()
            delay_days = float((d_paid - d_due).days)

        raw_late = str(rec.get("is_late") or "").strip().lower()
        if raw_late in ("1", "true", "yes", "late", "overdue", "delayed"):
            is_late = 1
        elif raw_late in ("0", "false", "no", "on-time", "ontime", "on time", "paid"):
            is_late = 0
        elif delay_days is not None:
            is_late = 1 if delay_days > 0 else 0
        else:
            errors.append(f"Row {row_num}: missing outcome value (Actual Paid Date / Delay Days / Is Late).")
            continue

        avg_delay_raw = str(rec.get("avg_past_delay_days") or "").strip()
        avg_delay = float(avg_delay_raw.replace(",", "")) if avg_delay_raw else None
        usual_raw = str(rec.get("usual_order_size") or "").strip()
        usual_size = parse_money(usual_raw) if usual_raw else None
        if usual_size is not None and not math.isfinite(usual_size):
            usual_size = None

        parsed.append(
            {
                "invoice_id": inv_id,
                "customer": customer,
                "amount": round(amount, 2),
                "due_date": due_date,
                "invoice_date": inv_date,
                "avg_past_delay_days": avg_delay,
                "usual_order_size": usual_size,
                "actual_paid_date": actual_paid,
                "payment_delay_days": delay_days,
                "is_late": is_late,
            }
        )

    if errors:
        raise CSVValidationError(
            f"Found {len(errors)} validation error(s) in the historical CSV.",
            row_errors=errors[:8],
        )
    if not parsed:
        raise CSVValidationError("No valid historical records were found.")
    return parsed


def _sanitize_csv_cell(val: Any) -> Any:
    """Prevent spreadsheet formula injection in untrusted text cells."""
    if isinstance(val, str) and val and val[0] in ("=", "+", "@"):
        return "'" + val
    return val


def generate_sample_csv_bytes() -> bytes:
    """Generate the exact 19-row sample CSV preserved from index.html."""
    headers = [
        "Invoice ID",
        "Customer",
        "Amount",
        "Due Date",
        "Outstanding Balance",
        "Invoice Date",
        "Avg Past Delay Days",
        "Usual Order Size",
    ]
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\r\n")
    writer.writerow(headers)
    for row in DEMO_ROWS:
        writer.writerow([
            row[0],
            row[1],
            format_inr(row[2]),
            row[3],
            format_inr(row[4]),
            row[5],
            row[6],
            format_inr(row[7]),
        ])
    return ("\ufeff" + buf.getvalue()).encode("utf-8")


def export_invoices_csv_bytes(enriched_invoices: list[dict[str, Any]]) -> bytes:
    """Export enriched invoices to CSV (preserving original columns plus new fields)."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\r\n")
    writer.writerow(EXPORT_HEADERS)
    for inv in enriched_invoices:
        writer.writerow([
            _sanitize_csv_cell(inv.get("id", "")),
            _sanitize_csv_cell(inv.get("customer", "")),
            inv.get("amount", 0),
            inv.get("due_date", ""),
            inv.get("outstanding_balance", 0),
            inv.get("invoice_date", ""),
            "" if inv.get("avg_past_delay_days") is None else inv.get("avg_past_delay_days"),
            "" if inv.get("usual_order_size") is None else inv.get("usual_order_size"),
            inv.get("promise_date", ""),
            inv.get("paid_amount", 0),
            inv.get("outstanding_balance", 0),
            inv.get("risk", ""),
            inv.get("risk_tier", ""),
            inv.get("score", 0),
            inv.get("due_status", ""),
            inv.get("actual_paid_date", ""),
            _sanitize_csv_cell(inv.get("notes", "")),
        ])
    return ("\ufeff" + buf.getvalue()).encode("utf-8")


def generate_historical_template_csv_bytes() -> bytes:
    """Return an empty header-only template for uploading real historical outcomes."""
    headers = [
        "Invoice ID",
        "Customer",
        "Amount",
        "Invoice Date",
        "Due Date",
        "Actual Paid Date",
        "Avg Past Delay Days",
        "Usual Order Size",
    ]
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\r\n")
    writer.writerow(headers)
    return ("\ufeff" + buf.getvalue()).encode("utf-8")
