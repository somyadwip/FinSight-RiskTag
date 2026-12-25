"""Backward-compatible, transparent rule-based risk engine and smart alerts."""

from __future__ import annotations

from datetime import date
from typing import Any
from urllib.parse import quote

from finsight.config import days_until, format_date_display, format_inr

RISK_PRIORITY = {"HIGH": 0, "WATCH": 1, "ON-TRACK": 2, "SETTLED": 3}

RISK_TIER_MAP = {
    "HIGH": "High Risk",
    "WATCH": "Medium Risk",
    "ON-TRACK": "Low Risk",
    "SETTLED": "Settled",
}


def risk_tier_label(risk_code: str) -> str:
    return RISK_TIER_MAP.get(risk_code, "Low Risk")


def score_invoice(
    invoice: dict[str, Any],
    *,
    reference_date: date | None = None,
    high_threshold: int = 55,
    watch_threshold: int = 20,
) -> dict[str, Any]:
    """Score a single invoice using the transparent heuristic rule engine.

    Preserves 100% compatibility with the baseline rule scoring logic while
    returning factor-level point breakdowns, due status, tier labels, and priority.
    NOTE: This is a rule-based heuristic score, NOT a trained ML prediction.
    """
    amount = max(0.0, float(invoice.get("amount") or 0.0))
    balance = max(0.0, float(invoice.get("outstanding_balance") or 0.0))
    avg_delay = invoice.get("avg_past_delay_days")
    usual_size = invoice.get("usual_order_size")
    due_str = str(invoice.get("due_date") or "")
    promise_str = str(invoice.get("promise_date") or "")

    reasons: list[str] = []
    factors: list[dict[str, Any]] = []
    score = 0

    # 1. Past payment delay factor (max +40)
    if avg_delay is None or avg_delay == "":
        msg = "Past payment-delay data was not provided."
        reasons.append(msg)
        factors.append({"factor": "Past Payment Delay", "points": 0, "max_points": 40, "status": "neutral", "detail": msg})
    else:
        delay_val = float(avg_delay)
        if delay_val >= 7:
            score += 40
            msg = f"Average past payment delay is {delay_val:g} days, which raises follow-up risk."
            status = "high"
            pts = 40
        elif delay_val >= 4:
            score += 22
            msg = f"Average past payment delay is {delay_val:g} days, a moderate delay signal."
            status = "medium"
            pts = 22
        else:
            msg = f"Average past payment delay is {delay_val:g} days, generally a low delay signal."
            status = "low"
            pts = 0
        reasons.append(msg)
        factors.append({"factor": "Past Payment Delay", "points": pts, "max_points": 40, "status": status, "detail": msg})

    # 2. Order-size spike factor (max +25)
    if usual_size is None or usual_size == "" or float(usual_size) <= 0:
        msg = "Usual order-size data was not provided."
        reasons.append(msg)
        factors.append({"factor": "Order Size Ratio", "points": 0, "max_points": 25, "status": "neutral", "detail": msg})
        ratio = None
    else:
        ratio = amount / float(usual_size)
        if ratio >= 1.5:
            score += 25
            msg = f"This invoice is {ratio:.1f}x the usual order size, an unusual order spike."
            status = "high"
            pts = 25
        else:
            msg = f"Invoice size is {ratio:.1f}x the usual order size, within the usual range."
            status = "low"
            pts = 0
        reasons.append(msg)
        factors.append({"factor": "Order Size Ratio", "points": pts, "max_points": 25, "status": status, "detail": msg})

    # 3. Due-date proximity / overdue factor (max +25)
    d_left = days_until(due_str, reference=reference_date)
    if d_left is None:
        due_status = "Unknown"
        msg = "Due date could not be parsed."
        factors.append({"factor": "Due Date Status", "points": 0, "max_points": 25, "status": "neutral", "detail": msg})
    elif balance <= 0:
        due_status = "Settled"
        msg = "Invoice has been fully settled."
        factors.append({"factor": "Due Date Status", "points": 0, "max_points": 25, "status": "low", "detail": msg})
    elif d_left < 0:
        overdue_days = abs(d_left)
        score += 25
        due_status = f"Overdue by {overdue_days} day{'s' if overdue_days != 1 else ''}"
        msg = f"The invoice is overdue by {overdue_days} day{'s' if overdue_days != 1 else ''}."
        factors.append({"factor": "Due Date Status", "points": 25, "max_points": 25, "status": "high", "detail": msg})
    elif d_left == 0:
        score += 15
        due_status = "Due today"
        msg = "The invoice is due today, so a timely check-in may help."
        factors.append({"factor": "Due Date Status", "points": 15, "max_points": 25, "status": "medium", "detail": msg})
    elif d_left <= 3:
        score += 15
        due_status = f"Due in {d_left} day{'s' if d_left != 1 else ''}"
        msg = f"The invoice is due in {d_left} day{'s' if d_left != 1 else ''}, so a timely check-in may help."
        factors.append({"factor": "Due Date Status", "points": 15, "max_points": 25, "status": "medium", "detail": msg})
    else:
        due_status = f"Due in {d_left} days"
        msg = f"The invoice is due in {d_left} days, leaving time for the normal reminder schedule."
        factors.append({"factor": "Due Date Status", "points": 0, "max_points": 25, "status": "low", "detail": msg})
    reasons.append(msg)

    # Promise-to-pay status (informational, doesn't alter base score parity)
    promise_days = days_until(promise_str, reference=reference_date) if promise_str else None
    promise_status = "None"
    if promise_str and balance > 0:
        if promise_days is not None and promise_days < 0:
            promise_status = f"Broken ({abs(promise_days)}d overdue)"
        elif promise_days == 0:
            promise_status = "Due Today"
        else:
            promise_status = f"Promised ({format_date_display(promise_str)})"
    elif balance <= 0:
        promise_status = "Settled"

    final_score = min(99, max(0, int(round(score))))
    if final_score >= high_threshold:
        base_risk = "HIGH"
    elif final_score >= watch_threshold:
        base_risk = "WATCH"
    else:
        base_risk = "ON-TRACK"

    partial_paid = 0 < balance < amount
    risk = base_risk
    if balance <= 0:
        risk = "SETTLED"
    elif partial_paid and risk == "HIGH":
        risk = "WATCH"

    if partial_paid:
        reasons[-1] = "A partial payment is recorded; the remaining balance is still open."
        factors.append(
            {
                "factor": "Partial Payment",
                "points": 0,
                "max_points": 0,
                "status": "low",
                "detail": f"{format_inr(amount - balance)} paid; {format_inr(balance)} remains open (High Risk downgraded to Watch).",
            }
        )

    if risk == "HIGH":
        action = "Confirm payment timing politely and ask whether any invoice details are needed."
    elif risk == "WATCH":
        action = "Send a friendly reminder and confirm the customer's expected payment date."
    elif risk == "SETTLED":
        action = "No follow-up is needed; this invoice has been fully paid."
    else:
        action = "Continue with the normal reminder schedule."

    # Collection priority score for ranking follow-up queue (balance + urgency)
    overdue_boost = max(0, -(d_left or 0)) * 2 if balance > 0 else 0
    broken_promise_boost = 25 if (promise_days is not None and promise_days < 0 and balance > 0) else 0
    balance_weight = min(20, (balance / 10000.0) * 2) if balance > 0 else 0
    collection_priority = round(final_score + overdue_boost + broken_promise_boost + balance_weight, 1) if balance > 0 else 0.0

    if risk == "SETTLED":
        display_tag = "SETTLED"
    elif partial_paid and risk == "WATCH":
        display_tag = "WATCH • PARTIAL PAID"
    elif risk == "HIGH":
        display_tag = "HIGH RISK"
    elif risk == "WATCH":
        display_tag = "WATCH"
    else:
        display_tag = "ON-TRACK"

    return {
        "risk": risk,
        "base_risk": base_risk,
        "risk_tier": risk_tier_label(risk),
        "display_tag": display_tag,
        "score": final_score,
        "score_type": "Rule-Based Heuristic",
        "reasons": reasons,
        "factors": factors,
        "action": action,
        "partial_paid": partial_paid,
        "days_until_due": d_left,
        "due_status": due_status,
        "order_size_ratio": round(ratio, 2) if ratio is not None else None,
        "promise_status": promise_status,
        "collection_priority": collection_priority,
        "is_overdue": bool(balance > 0 and d_left is not None and d_left < 0),
        "is_broken_promise": bool(balance > 0 and promise_days is not None and promise_days < 0),
    }


def enrich_invoices(
    invoices: list[dict[str, Any]],
    *,
    reference_date: date | None = None,
    high_threshold: int = 55,
    watch_threshold: int = 20,
) -> list[dict[str, Any]]:
    """Return copies of invoice records enriched with scoring metadata."""
    enriched = []
    for inv in invoices:
        row = dict(inv)
        row.update(
            score_invoice(
                row,
                reference_date=reference_date,
                high_threshold=high_threshold,
                watch_threshold=watch_threshold,
            )
        )
        enriched.append(row)
    return enriched


def generate_reminder_message(invoice: dict[str, Any], tone: str = "polite") -> str:
    """Generate a ready-to-copy payment follow-up message (never sent automatically)."""
    customer = invoice.get("customer", "Customer")
    inv_id = invoice.get("id", "")
    amount_str = format_inr(invoice.get("amount", 0))
    balance_str = format_inr(invoice.get("outstanding_balance", 0))
    due_str = format_date_display(invoice.get("due_date", ""))
    promise_str = format_date_display(invoice.get("promise_date", ""))

    if invoice.get("outstanding_balance", 0) <= 0:
        return (
            f"Hi {customer}, thank you for settling invoice {inv_id} ({amount_str}) in full. "
            "We appreciate your prompt payment and look forward to continuing to work together."
        )

    if tone == "overdue":
        return (
            f"Hi {customer}, this is a gentle reminder that invoice {inv_id} "
            f"(outstanding balance: {balance_str}, originally {amount_str}) was due on {due_str}. "
            "Could you please share an update on the payment status or expected transfer date? "
            "Please let us know if you need the invoice copy resent or have any queries. Thank you!"
        )
    if tone == "promise":
        return (
            f"Hi {customer}, following up on our note regarding invoice {inv_id} "
            f"(balance: {balance_str}) with the expected payment date of {promise_str}. "
            "Could you please confirm if the transfer is still on schedule? "
            "Thank you for your cooperation!"
        )
    # Default polite check-in wording
    balance_note = f" (remaining balance {balance_str})" if invoice.get("partial_paid") else ""
    return (
        f"Hi {customer}, hope you are doing well. Just checking in about invoice {inv_id} "
        f"for {amount_str}{balance_note}, due {due_str}. Could you please share a convenient "
        "expected payment date? Let me know if you need me to resend any details. Thank you!"
    )


def whatsapp_reminder_url(message: str) -> str:
    """Build a WhatsApp Web share URL pre-filled with a check-in message."""
    return f"https://wa.me/?text={quote(str(message or ''))}"


def generate_smart_alerts(
    enriched_invoices: list[dict[str, Any]],
    *,
    reminder_window_days: int = 7,
) -> dict[str, list[dict[str, Any]]]:
    """Build categorized actionable alerts from current invoice state."""
    overdue: list[dict[str, Any]] = []
    upcoming: list[dict[str, Any]] = []
    broken_promises: list[dict[str, Any]] = []
    high_risk_customers: dict[str, dict[str, Any]] = {}

    for inv in enriched_invoices:
        bal = float(inv.get("outstanding_balance") or 0)
        if bal <= 0:
            continue
        d_left = inv.get("days_until_due")
        if inv.get("is_overdue"):
            overdue.append(
                {
                    "severity": "high",
                    "invoice_id": inv["id"],
                    "customer": inv["customer"],
                    "balance": bal,
                    "due_date": inv["due_date"],
                    "days_overdue": abs(d_left or 0),
                    "score": inv["score"],
                    "message": f"{inv['id']} ({inv['customer']}) is overdue by {abs(d_left or 0)} day(s) — {format_inr(bal)} open.",
                    "action": inv["action"],
                }
            )
        elif d_left is not None and 0 <= d_left <= reminder_window_days:
            when = "due today" if d_left == 0 else f"due in {d_left} day(s)"
            upcoming.append(
                {
                    "severity": "medium" if d_left <= 3 else "info",
                    "invoice_id": inv["id"],
                    "customer": inv["customer"],
                    "balance": bal,
                    "due_date": inv["due_date"],
                    "days_left": d_left,
                    "score": inv["score"],
                    "message": f"{inv['id']} ({inv['customer']}) is {when} — {format_inr(bal)} open.",
                    "action": "Send a friendly pre-due reminder and confirm expected transfer date.",
                }
            )

        if inv.get("is_broken_promise"):
            broken_promises.append(
                {
                    "severity": "high",
                    "invoice_id": inv["id"],
                    "customer": inv["customer"],
                    "balance": bal,
                    "promise_date": inv["promise_date"],
                    "message": f"{inv['id']} ({inv['customer']}) missed promise date {format_date_display(inv['promise_date'])} — {format_inr(bal)} open.",
                    "action": "Follow up immediately to confirm a revised payment date.",
                }
            )

        if inv.get("risk") in ("HIGH", "WATCH"):
            cust = inv["customer"]
            entry = high_risk_customers.setdefault(
                cust,
                {
                    "customer": cust,
                    "open_balance": 0.0,
                    "high_count": 0,
                    "watch_count": 0,
                    "max_score": 0,
                    "invoices": [],
                },
            )
            entry["open_balance"] += bal
            if inv["risk"] == "HIGH":
                entry["high_count"] += 1
            else:
                entry["watch_count"] += 1
            entry["max_score"] = max(entry["max_score"], inv["score"])
            entry["invoices"].append(inv["id"])

    overdue.sort(key=lambda x: (-x["days_overdue"], -x["balance"]))
    upcoming.sort(key=lambda x: (x["days_left"], -x["balance"]))
    broken_promises.sort(key=lambda x: -x["balance"])

    cust_warnings = [
        {
            "severity": "high" if v["high_count"] > 0 else "medium",
            **v,
            "message": (
                f"{v['customer']} has {v['high_count']} High Risk and {v['watch_count']} Watch "
                f"invoice(s) totaling {format_inr(v['open_balance'])}."
            ),
        }
        for v in high_risk_customers.values()
        if v["high_count"] > 0 or v["open_balance"] >= 50000
    ]
    cust_warnings.sort(key=lambda x: (-x["high_count"], -x["open_balance"]))

    return {
        "overdue": overdue,
        "upcoming": upcoming,
        "broken_promises": broken_promises,
        "high_risk_customers": cust_warnings,
    }


def collection_priority_queue(enriched_invoices: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return open invoices ranked by collection priority."""
    open_items = [inv for inv in enriched_invoices if float(inv.get("outstanding_balance") or 0) > 0]
    return sorted(
        open_items,
        key=lambda x: (-x["collection_priority"], RISK_PRIORITY.get(x["risk"], 9), -x["outstanding_balance"]),
    )
