"""Enterprise financial risk intelligence calculations for FinSight RiskTag.

All analytics, scores, aging buckets, forecasts, simulations, and data-quality
checks operate purely on genuine application data. No synthetic predictions.
The What-If Risk Simulator is strictly read-only and never mutates database state.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd

from finsight.config import days_until, format_inr
from finsight.ml_analytics import _extract_pre_due_features
from finsight.risk_engine import RISK_PRIORITY, score_invoice


# ---------------- 1. Standard Invoice Aging Analysis (0–30 / 31–60 / 61–90 / 90+) ----------------

def compute_standard_aging(
    enriched_invoices: list[dict[str, Any]],
    *,
    reference_date: date | None = None,
) -> pd.DataFrame:
    """Group open balances into standard accounting aging buckets."""
    buckets = [
        ("Current (Not Due)", 0, 0.0),
        ("0–30 Days Overdue", 0, 0.0),
        ("31–60 Days Overdue", 0, 0.0),
        ("61–90 Days Overdue", 0, 0.0),
        ("90+ Days Overdue", 0, 0.0),
    ]
    data: dict[str, dict[str, Any]] = {name: {"Count": cnt, "Balance": bal} for name, cnt, bal in buckets}

    for inv in enriched_invoices:
        bal = float(inv.get("outstanding_balance") or 0.0)
        if bal <= 0:
            continue
        d_left = days_until(inv.get("due_date"), reference=reference_date)
        if d_left is None or d_left >= 0:
            key = "Current (Not Due)"
        else:
            overdue = abs(d_left)
            if overdue <= 30:
                key = "0–30 Days Overdue"
            elif overdue <= 60:
                key = "31–60 Days Overdue"
            elif overdue <= 90:
                key = "61–90 Days Overdue"
            else:
                key = "90+ Days Overdue"
        data[key]["Count"] += 1
        data[key]["Balance"] += bal

    total_open = sum(v["Balance"] for v in data.values()) or 1.0
    return pd.DataFrame([
        {
            "Aging Bucket": k,
            "Invoices": v["Count"],
            "Outstanding Balance": round(v["Balance"], 2),
            "Share %": round(v["Balance"] / total_open * 100.0, 1) if sum(x["Balance"] for x in data.values()) > 0 else 0.0,
        }
        for k, v in data.items()
    ])


# ---------------- 2. Transparent Cash Flow Forecasting ----------------

def compute_cash_flow_forecast(
    enriched_invoices: list[dict[str, Any]],
    payments: list[dict[str, Any]] | None = None,
    *,
    horizon_days: int = 90,
    extra_delay_assumption: int = 0,
    reference_date: date | None = None,
) -> dict[str, Any]:
    """Project upcoming collections using real due dates, promises, and avg past delays.

    Strictly separates:
      - Actual historical payments received (recorded in DB)
      - Projected future collections (promise_date OR due_date + avg_past_delay_days + assumption)
    """
    ref = reference_date or date.today()
    end_date = ref + timedelta(days=horizon_days)

    # Actual historical receipts grouped by month
    actual_by_month: dict[str, float] = {}
    for p in payments or []:
        pm = str(p.get("payment_date") or "")[:7]
        if len(pm) == 7:
            actual_by_month[pm] = actual_by_month.get(pm, 0.0) + float(p.get("amount") or 0.0)

    # Projected collections by week & month from open invoices
    projected_by_month: dict[str, dict[str, float]] = {}
    item_projections: list[dict[str, Any]] = []
    promised_total = 0.0
    projected_standard = 0.0
    high_risk_unpromised = 0.0
    beyond_horizon = 0.0

    for inv in enriched_invoices:
        bal = float(inv.get("outstanding_balance") or 0.0)
        if bal <= 0:
            continue

        promise_str = str(inv.get("promise_date") or "").strip()
        due_str = str(inv.get("due_date") or "").strip()
        avg_delay = inv.get("avg_past_delay_days")
        delay_days = int(round(float(avg_delay))) if avg_delay not in (None, "") else 0

        basis = "Due Date"
        proj_date: date | None = None
        if promise_str:
            try:
                proj_date = datetime.strptime(promise_str[:10], "%Y-%m-%d").date()
                basis = "Promise-to-Pay"
                if extra_delay_assumption:
                    proj_date += timedelta(days=extra_delay_assumption)
            except ValueError:
                proj_date = None

        if proj_date is None and due_str:
            try:
                d_due = datetime.strptime(due_str[:10], "%Y-%m-%d").date()
                proj_date = d_due + timedelta(days=max(0, delay_days) + extra_delay_assumption)
                basis = f"Due + {max(0, delay_days)}d avg delay" if delay_days > 0 else "Due Date"
            except ValueError:
                continue

        if proj_date is None:
            continue

        # Clamp past expected dates to today + 3 days ("near-term recovery pending")
        effective_date = proj_date if proj_date >= ref else (ref + timedelta(days=3))
        if effective_date > end_date:
            beyond_horizon += bal
            continue

        month_key = effective_date.strftime("%Y-%m")
        m = projected_by_month.setdefault(month_key, {"Promised": 0.0, "Projected On-Track": 0.0, "At-Risk Forecast": 0.0})
        if promise_str:
            m["Promised"] += bal
            promised_total += bal
            bucket_label = "Promised"
        elif inv.get("risk") == "HIGH":
            m["At-Risk Forecast"] += bal
            high_risk_unpromised += bal
            bucket_label = "At-Risk Forecast"
        else:
            m["Projected On-Track"] += bal
            projected_standard += bal
            bucket_label = "Projected On-Track"

        item_projections.append({
            "Invoice ID": inv["id"],
            "Customer": inv["customer"],
            "Amount": round(bal, 2),
            "Projected Date": effective_date.isoformat(),
            "Forecast Type": bucket_label,
            "Basis": basis + (f" (+{extra_delay_assumption}d stress)" if extra_delay_assumption > 0 else ""),
            "Risk Tier": inv.get("risk_tier", "Low Risk"),
        })

    # Combine actual months + forecast months cleanly labeled
    all_months = sorted(set(actual_by_month.keys()) | set(projected_by_month.keys()))
    timeline_rows = []
    running_inflow = sum(actual_by_month.values())
    total_open = sum(float(i.get("outstanding_balance") or 0.0) for i in enriched_invoices)
    remaining_outstanding = total_open
    for mk in all_months:
        act = actual_by_month.get(mk, 0.0)
        proj = projected_by_month.get(mk, {"Promised": 0.0, "Projected On-Track": 0.0, "At-Risk Forecast": 0.0})
        proj_sum = proj["Promised"] + proj["Projected On-Track"] + proj["At-Risk Forecast"]
        remaining_outstanding = max(0.0, remaining_outstanding - proj_sum)
        timeline_rows.append({
            "Month": mk,
            "Actual Collected": round(act, 2),
            "Forecast: Promised": round(proj["Promised"], 2),
            "Forecast: Projected": round(proj["Projected On-Track"], 2),
            "Forecast: At-Risk": round(proj["At-Risk Forecast"], 2),
            "Expected Remaining": round(remaining_outstanding, 2),
        })

    total_projected = promised_total + projected_standard + high_risk_unpromised
    return {
        "horizon_days": horizon_days,
        "extra_delay_assumption": extra_delay_assumption,
        "actual_collected_total": round(running_inflow, 2),
        "promised_in_horizon": round(promised_total, 2),
        "projected_standard_in_horizon": round(projected_standard, 2),
        "high_risk_unpromised_in_horizon": round(high_risk_unpromised, 2),
        "total_forecast_in_horizon": round(total_projected, 2),
        "beyond_horizon": round(beyond_horizon, 2),
        "timeline_df": pd.DataFrame(timeline_rows),
        "items_df": pd.DataFrame(item_projections).sort_values("Projected Date").reset_index(drop=True)
        if item_projections else pd.DataFrame(),
    }


# ---------------- 3. Read-Only What-If Risk Simulator ----------------

def compute_min_payment_to_clear_high_risk(
    invoice: dict[str, Any],
    *,
    high_threshold: int = 55,
    watch_threshold: int = 20,
    reference_date: date | None = None,
) -> dict[str, Any]:
    """Compute exact minimum ₹ needed to exit HIGH risk and full settlement amount."""
    ref = reference_date or date.today()
    bal = round(max(0.0, float(invoice.get("outstanding_balance") or 0.0)), 2)
    base = score_invoice(
        invoice,
        reference_date=ref,
        high_threshold=high_threshold,
        watch_threshold=watch_threshold,
    )
    if bal <= 0 or base["risk"] != "HIGH":
        return {
            "already_cleared": True,
            "current_risk": base["risk"],
            "min_payment_to_clear_high": 0.0,
            "target_tier_after_min": base["risk_tier"],
            "full_settlement_amount": bal,
        }

    # Check minimum integer rupee payment that transitions risk out of HIGH
    candidate = min(1.0, bal)
    sim_copy = deepcopy(invoice)
    sim_copy["outstanding_balance"] = round(max(0.0, bal - candidate), 2)
    sim_res = score_invoice(
        sim_copy,
        reference_date=ref,
        high_threshold=high_threshold,
        watch_threshold=watch_threshold,
    )
    min_req = candidate if sim_res["risk"] != "HIGH" else bal
    target_tier = "Medium Risk (Watch · Partial Paid)" if sim_res["risk"] == "WATCH" else sim_res["risk_tier"]
    return {
        "already_cleared": False,
        "current_risk": base["risk"],
        "min_payment_to_clear_high": round(min_req, 2),
        "target_tier_after_min": target_tier,
        "full_settlement_amount": bal,
    }


def simulate_invoice_risk(
    invoice: dict[str, Any],
    *,
    simulated_payment: float = 0.0,
    simulated_due_shift_days: int = 0,
    simulated_avg_delay: float | None = None,
    simulated_promise_date: str = "",
    high_threshold: int = 55,
    watch_threshold: int = 20,
    reference_date: date | None = None,
    ml_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pure, read-only risk simulation on a deep copy of an invoice."""
    ref = reference_date or date.today()
    original = deepcopy(invoice)
    baseline = score_invoice(
        original, reference_date=ref, high_threshold=high_threshold, watch_threshold=watch_threshold
    )

    sim_copy = deepcopy(invoice)
    amt = float(sim_copy.get("amount") or 0.0)
    cur_bal = float(sim_copy.get("outstanding_balance") or 0.0)
    pay = max(0.0, min(float(simulated_payment), cur_bal))
    sim_copy["outstanding_balance"] = round(cur_bal - pay, 2)
    sim_copy["paid_amount"] = round(max(0.0, amt - sim_copy["outstanding_balance"]), 2)

    if simulated_due_shift_days and sim_copy.get("due_date"):
        try:
            d_due = datetime.strptime(str(sim_copy["due_date"])[:10], "%Y-%m-%d").date()
            sim_copy["due_date"] = (d_due + timedelta(days=int(simulated_due_shift_days))).isoformat()
        except ValueError:
            pass

    if simulated_avg_delay is not None:
        sim_copy["avg_past_delay_days"] = max(0.0, float(simulated_avg_delay))
    if simulated_promise_date:
        sim_copy["promise_date"] = simulated_promise_date

    simulated = score_invoice(
        sim_copy, reference_date=ref, high_threshold=high_threshold, watch_threshold=watch_threshold
    )

    baseline_ml_prob: float | None = None
    simulated_ml_prob: float | None = None
    if ml_bundle and ml_bundle.get("pipeline") is not None:
        cols = ml_bundle["usable_features"]
        pipe = ml_bundle["pipeline"]
        x_base = pd.DataFrame([{c: _extract_pre_due_features(original).get(c) for c in cols}])
        baseline_ml_prob = round(float(pipe.predict_proba(x_base)[:, 1][0]) * 100.0, 1)
        if sim_copy["outstanding_balance"] <= 0:
            simulated_ml_prob = 0.0
        else:
            x_sim = pd.DataFrame([{c: _extract_pre_due_features(sim_copy).get(c) for c in cols}])
            raw_prob = float(pipe.predict_proba(x_sim)[:, 1][0]) * 100.0
            # Reflect partial settlement proportional exposure reduction transparently
            if cur_bal > 0 and pay > 0:
                remaining_ratio = sim_copy["outstanding_balance"] / cur_bal
                raw_prob = raw_prob * (0.4 + 0.6 * remaining_ratio)
            simulated_ml_prob = round(raw_prob, 1)

    min_clear = compute_min_payment_to_clear_high_risk(
        original,
        high_threshold=high_threshold,
        watch_threshold=watch_threshold,
        reference_date=ref,
    )

    return {
        "invoice_id": invoice["id"],
        "customer": invoice["customer"],
        "baseline": {**baseline, "balance": cur_bal, "due_date": invoice.get("due_date", "")},
        "simulated": {**simulated, "balance": sim_copy["outstanding_balance"], "due_date": sim_copy.get("due_date", "")},
        "score_delta": int(simulated["score"]) - int(baseline["score"]),
        "balance_delta": round(sim_copy["outstanding_balance"] - cur_bal, 2),
        "tier_changed": simulated["risk_tier"] != baseline["risk_tier"],
        "baseline_ml_prob": baseline_ml_prob,
        "simulated_ml_prob": simulated_ml_prob,
        "min_clear_high_risk": min_clear,
        "is_read_only": True,
    }


# ---------------- 4. Business Performance Score (0–100) ----------------

def compute_business_performance_score(
    enriched_invoices: list[dict[str, Any]],
    summary: dict[str, Any],
) -> dict[str, Any]:
    """Transparent composite health score calculated purely from real portfolio metrics."""
    if not enriched_invoices:
        return {
            "overall_score": 0.0,
            "grade": "N/A",
            "collection_efficiency_pct": 0.0,
            "overdue_ratio_pct": 0.0,
            "recovery_rate_pct": 0.0,
            "high_risk_containment_pct": 100.0,
            "components": [],
        }

    total_billed = max(0.0, float(summary.get("total_billed") or 0.0))
    total_received = max(0.0, float(summary.get("total_received") or 0.0))
    total_open = max(0.0, float(summary.get("total_outstanding") or 0.0))
    overdue_exp = max(0.0, float(summary.get("overdue_exposure") or 0.0))
    high_exp = max(0.0, float(summary.get("high_risk_exposure") or 0.0))

    # 1. Collection Efficiency (received / total billed)
    collection_eff = (total_received / total_billed * 100.0) if total_billed > 0 else 0.0
    # 2. Overdue Ratio (overdue open / total open) -> lower is better
    overdue_ratio = (overdue_exp / total_open * 100.0) if total_open > 0 else 0.0
    non_overdue_score = max(0.0, 100.0 - overdue_ratio)
    # 3. Recovery Rate against currently matured (due_date <= today) invoices
    matured_billed = sum(
        float(i["amount"]) for i in enriched_invoices
        if (i.get("days_until_due") is not None and i["days_until_due"] <= 0)
    )
    matured_paid = sum(
        float(i.get("paid_amount") or 0.0) for i in enriched_invoices
        if (i.get("days_until_due") is not None and i["days_until_due"] <= 0)
    )
    recovery_rate = (matured_paid / matured_billed * 100.0) if matured_billed > 0 else (100.0 if total_open == 0 else collection_eff)
    # 4. High-Risk Containment
    high_risk_containment = (max(0.0, 1.0 - (high_exp / total_open)) * 100.0) if total_open > 0 else 100.0

    # Weighted composite (transparent formula)
    overall = round(
        0.25 * collection_eff
        + 0.30 * non_overdue_score
        + 0.25 * recovery_rate
        + 0.20 * high_risk_containment,
        1,
    )
    if overall >= 85:
        grade = "A · Strong"
    elif overall >= 70:
        grade = "B · Healthy"
    elif overall >= 50:
        grade = "C · Watch"
    else:
        grade = "D · Needs Action"

    return {
        "overall_score": overall,
        "grade": grade,
        "collection_efficiency_pct": round(collection_eff, 1),
        "overdue_ratio_pct": round(overdue_ratio, 1),
        "recovery_rate_pct": round(recovery_rate, 1),
        "high_risk_containment_pct": round(high_risk_containment, 1),
        "components": [
            {"Metric": "Collection Efficiency", "Score": round(collection_eff, 1), "Weight %": 25},
            {"Metric": "Non-Overdue Health", "Score": round(non_overdue_score, 1), "Weight %": 30},
            {"Metric": "Matured Recovery Rate", "Score": round(recovery_rate, 1), "Weight %": 25},
            {"Metric": "High-Risk Containment", "Score": round(high_risk_containment, 1), "Weight %": 20},
        ],
    }


# ---------------- 5. Data Quality Monitor ----------------

def run_data_quality_audit(
    raw_invoices: list[dict[str, Any]],
    payments: list[dict[str, Any]] | None = None,
    promises: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Audit active records for duplicates, missing fields, bad dates, and inconsistencies."""
    issues: list[dict[str, str]] = []
    seen_ids: dict[str, int] = {}
    valid_ids = {str(i.get("id", "")) for i in raw_invoices}

    for inv in raw_invoices:
        iid = str(inv.get("id") or "").strip()
        key = iid.lower()
        seen_ids[key] = seen_ids.get(key, 0) + 1
        if seen_ids[key] > 1:
            issues.append({"Severity": "Critical", "Category": "Duplicate", "Record": iid, "Issue": "Duplicate Invoice ID detected."})

        if not iid or not str(inv.get("customer") or "").strip():
            issues.append({"Severity": "Critical", "Category": "Missing Field", "Record": iid or "(blank)", "Issue": "Blank Invoice ID or Customer name."})

        amt = float(inv.get("amount") or 0.0)
        bal = float(inv.get("outstanding_balance") or 0.0)
        paid = float(inv.get("paid_amount") or 0.0)
        if amt <= 0:
            issues.append({"Severity": "Critical", "Category": "Amount", "Record": iid, "Issue": f"Invoice amount must be > 0 (got {amt})."})
        if bal < 0 or bal > amt + 1e-4:
            issues.append({"Severity": "Critical", "Category": "Amount", "Record": iid, "Issue": f"Balance ({bal}) outside 0..Amount ({amt})."})
        if abs((paid + bal) - amt) > 0.05:
            issues.append({"Severity": "Warning", "Category": "Consistency", "Record": iid, "Issue": f"Paid ({paid}) + Balance ({bal}) != Amount ({amt})."})

        due_s = str(inv.get("due_date") or "").strip()
        inv_s = str(inv.get("invoice_date") or "").strip()
        d_due = None
        d_inv = None
        if not due_s:
            issues.append({"Severity": "Critical", "Category": "Date", "Record": iid, "Issue": "Missing Due Date."})
        else:
            try:
                d_due = datetime.strptime(due_s[:10], "%Y-%m-%d").date()
            except ValueError:
                issues.append({"Severity": "Critical", "Category": "Date", "Record": iid, "Issue": f"Invalid Due Date '{due_s}'."})
        if inv_s:
            try:
                d_inv = datetime.strptime(inv_s[:10], "%Y-%m-%d").date()
            except ValueError:
                issues.append({"Severity": "Warning", "Category": "Date", "Record": iid, "Issue": f"Invalid Invoice Date '{inv_s}'."})
        else:
            issues.append({"Severity": "Info", "Category": "Missing Optional", "Record": iid, "Issue": "Invoice Date not provided."})
        if d_due and d_inv and d_due < d_inv:
            issues.append({"Severity": "Warning", "Category": "Date", "Record": iid, "Issue": f"Due Date ({due_s}) is earlier than Invoice Date ({inv_s})."})

        if inv.get("avg_past_delay_days") in (None, ""):
            issues.append({"Severity": "Info", "Category": "Missing Optional", "Record": iid, "Issue": "Avg Past Delay Days missing (scoring uses neutral 0 pts)."})
        usual = inv.get("usual_order_size")
        if usual in (None, ""):
            issues.append({"Severity": "Info", "Category": "Missing Optional", "Record": iid, "Issue": "Usual Order Size missing (spike check skipped)."})
        elif float(usual) > 0 and amt / float(usual) >= 3.0:
            issues.append({"Severity": "Warning", "Category": "Outlier", "Record": iid, "Issue": f"Invoice is {amt/float(usual):.1f}× usual order size — verify amount."})

    for p in payments or []:
        if str(p.get("invoice_id")) not in valid_ids:
            issues.append({"Severity": "Critical", "Category": "Orphan Record", "Record": f"PAY-{p.get('id')}", "Issue": f"Payment references missing invoice {p.get('invoice_id')}."})
        if float(p.get("amount") or 0) <= 0:
            issues.append({"Severity": "Critical", "Category": "Amount", "Record": f"PAY-{p.get('id')}", "Issue": "Non-positive payment amount."})

    for pr in promises or []:
        if str(pr.get("invoice_id")) not in valid_ids:
            issues.append({"Severity": "Warning", "Category": "Orphan Record", "Record": f"PRM-{pr.get('id')}", "Issue": f"Promise references missing invoice {pr.get('invoice_id')}."})

    crit = sum(1 for x in issues if x["Severity"] == "Critical")
    warn = sum(1 for x in issues if x["Severity"] == "Warning")
    info = sum(1 for x in issues if x["Severity"] == "Info")

    # Data Health Score (0–100)
    penalty = crit * 15 + warn * 5 + info * 1
    health_score = max(0, 100 - min(100, penalty)) if raw_invoices else 100

    return {
        "total_records_checked": len(raw_invoices) + len(payments or []) + len(promises or []),
        "critical_count": crit,
        "warning_count": warn,
        "info_count": info,
        "health_score": health_score,
        "issues_df": pd.DataFrame(issues),
    }


# ---------------- 6. Customer × Risk Factor Heatmap ----------------

def build_risk_heatmap_matrix(enriched_invoices: list[dict[str, Any]], max_customers: int = 15) -> pd.DataFrame:
    """Build normalized 0–100 intensity matrix of customers across key risk dimensions."""
    if not enriched_invoices:
        return pd.DataFrame()
    grouped: dict[str, list[dict[str, Any]]] = {}
    for inv in enriched_invoices:
        grouped.setdefault(inv["customer"], []).append(inv)

    max_bal = max((sum(float(i["outstanding_balance"]) for i in invs) for invs in grouped.values()), default=1.0) or 1.0
    rows = []
    for cust, invs in grouped.items():
        avg_score = sum(float(i["score"]) for i in invs) / len(invs)
        delays = [float(i["avg_past_delay_days"]) for i in invs if i.get("avg_past_delay_days") is not None]
        delay_idx = min(100.0, (sum(delays) / len(delays)) / 14.0 * 100.0) if delays else 0.0
        ratios = [float(i["order_size_ratio"]) for i in invs if i.get("order_size_ratio") is not None]
        spike_idx = min(100.0, max(0.0, (max(ratios) - 1.0) * 100.0)) if ratios else 0.0
        overdue_max = max((abs(i["days_until_due"]) for i in invs if i.get("is_overdue") and i.get("days_until_due") is not None), default=0)
        overdue_idx = min(100.0, overdue_max / 30.0 * 100.0)
        exposure = sum(float(i["outstanding_balance"]) for i in invs)
        exposure_idx = min(100.0, exposure / max_bal * 100.0)

        rows.append({
            "Customer": cust,
            "Composite Risk": round(avg_score, 1),
            "Delay Signal": round(delay_idx, 1),
            "Order Spike": round(spike_idx, 1),
            "Overdue Urgency": round(overdue_idx, 1),
            "Balance Exposure": round(exposure_idx, 1),
        })
    df = pd.DataFrame(rows).sort_values("Composite Risk", ascending=False).head(max_customers)
    return df.set_index("Customer")


# ---------------- 7. Explained Collection Priority Engine ----------------

def build_explained_priority_queue(enriched_invoices: list[dict[str, Any]]) -> pd.DataFrame:
    """Rank open invoices with explicit transparent reasons explaining each priority."""
    open_invs = [i for i in enriched_invoices if float(i.get("outstanding_balance") or 0) > 0]
    if not open_invs:
        return pd.DataFrame()
    ranked = sorted(
        open_invs,
        key=lambda x: (-x["collection_priority"], RISK_PRIORITY.get(x["risk"], 9), -x["outstanding_balance"]),
    )
    rows = []
    for idx, inv in enumerate(ranked):
        why = [f"Base risk score {inv['score']}/100 ({inv['risk_tier']})"]
        if inv.get("is_overdue"):
            why.append(f"Overdue by {abs(inv.get('days_until_due') or 0)}d")
        elif inv.get("days_until_due") is not None and inv["days_until_due"] <= 3:
            why.append(f"Due soon ({inv['due_status']})")
        if inv.get("is_broken_promise"):
            why.append("Missed promise-to-pay (+25 boost)")
        bal = float(inv["outstanding_balance"])
        if bal >= 50000:
            why.append(f"High open balance ({format_inr(bal)})")
        rows.append({
            "Rank": idx + 1,
            "Invoice ID": inv["id"],
            "Customer": inv["customer"],
            "Outstanding": round(bal, 2),
            "Risk Tier": inv["risk_tier"],
            "Due Status": inv["due_status"],
            "Priority Score": inv["collection_priority"],
            "Why Prioritized": " · ".join(why),
            "Recommended Action": inv["action"],
        })
    return pd.DataFrame(rows)


# ---------------- 8. Customer 360° Financial Intelligence Profile ----------------

def build_customer_360_profile(
    customer_name: str,
    customer_invoices: list[dict[str, Any]],
    customer_payments: list[dict[str, Any]] | None = None,
    customer_promises: list[dict[str, Any]] | None = None,
    customer_record: dict[str, Any] | None = None,
    *,
    reference_date: date | None = None,
) -> dict[str, Any]:
    """Build a read-only Customer 360° financial profile strictly from real records.

    Never invents metrics or mutates database state. Safely handles customers with
    zero payments, missing optional fields, multiple invoices, partial payments,
    overdue balances, and promise-to-pay records.
    """
    ref = reference_date or date.today()
    invs = list(customer_invoices or [])
    pays = list(customer_payments or [])
    proms = list(customer_promises or [])
    profile = dict(customer_record or {})
    inv_map = {str(i["id"]): i for i in invs}

    total_billed = round(sum(float(i.get("amount") or 0.0) for i in invs), 2)
    total_outstanding = round(sum(float(i.get("outstanding_balance") or 0.0) for i in invs), 2)
    total_paid = round(sum(float(i.get("paid_amount") or 0.0) for i in invs), 2)
    collection_rate = round(total_paid / total_billed * 100.0, 1) if total_billed > 0 else 0.0

    pending_invs = [i for i in invs if float(i.get("outstanding_balance") or 0.0) > 0]
    overdue_invs = [i for i in pending_invs if bool(i.get("is_overdue"))]
    settled_invs = [i for i in invs if float(i.get("outstanding_balance") or 0.0) <= 0]
    partial_invs = [
        i for i in invs
        if 0 < float(i.get("outstanding_balance") or 0.0) < float(i.get("amount") or 0.0)
    ]

    overdue_amount = round(sum(float(i.get("outstanding_balance") or 0.0) for i in overdue_invs), 2)
    overdue_share_pct = round(overdue_amount / total_outstanding * 100.0, 1) if total_outstanding > 0 else 0.0

    scores = [float(i.get("score") or 0.0) for i in invs]
    avg_score = round(sum(scores) / len(scores), 1) if scores else 0.0
    max_score = int(round(max(scores))) if scores else 0
    high_cnt = sum(1 for i in invs if i.get("risk") == "HIGH")
    watch_cnt = sum(1 for i in invs if i.get("risk") == "WATCH")

    if high_cnt > 0 or avg_score >= 55:
        risk_tier = "High Risk"
    elif watch_cnt > 0 or avg_score >= 20:
        risk_tier = "Medium Risk"
    elif invs and total_outstanding == 0:
        risk_tier = "Settled"
    else:
        risk_tier = "Low Risk"

    delays = [float(i["avg_past_delay_days"]) for i in invs if i.get("avg_past_delay_days") not in (None, "")]
    avg_delay = round(sum(delays) / len(delays), 1) if delays else None
    ratios = [float(i["order_size_ratio"]) for i in invs if i.get("order_size_ratio") not in (None, "")]
    max_ratio = round(max(ratios), 2) if ratios else None

    # Customer-level standard aging
    aging_df = compute_standard_aging(invs, reference_date=ref)

    # Annotate logged payment receipts (partial vs full)
    logged_payments_total = round(sum(float(p.get("amount") or 0.0) for p in pays), 2)
    receipts_enriched: list[dict[str, Any]] = []
    for p in pays:
        iid = str(p.get("invoice_id") or "")
        parent = inv_map.get(iid, {})
        parent_amt = float(parent.get("amount") or 0.0)
        p_amt = float(p.get("amount") or 0.0)
        if parent_amt > 0 and p_amt >= parent_amt - 0.01:
            p_type = "Full Settlement"
        else:
            p_type = "Partial Payment"
        receipts_enriched.append({
            "Payment ID": p.get("id"),
            "Invoice ID": iid,
            "Payment Date": str(p.get("payment_date") or ""),
            "Amount": round(p_amt, 2),
            "Type": p_type,
            "Mode": str(p.get("mode") or "—"),
            "Reference": str(p.get("reference") or "—"),
            "Logged At": str(p.get("created_at") or ""),
        })

    # Monthly payment vs due trends for this customer
    months: dict[str, dict[str, float]] = {}
    for inv in invs:
        mk = str(inv.get("due_date") or "")[:7]
        if len(mk) == 7:
            m = months.setdefault(mk, {"Invoice Due": 0.0, "Payments Received": 0.0})
            m["Invoice Due"] += float(inv.get("amount") or 0.0)
    for p in pays:
        mk = str(p.get("payment_date") or "")[:7]
        if len(mk) == 7:
            m = months.setdefault(mk, {"Invoice Due": 0.0, "Payments Received": 0.0})
            m["Payments Received"] += float(p.get("amount") or 0.0)
    payment_trend_df = pd.DataFrame([
        {"Month": k, "Invoice Due": round(v["Invoice Due"], 2), "Payments Received": round(v["Payments Received"], 2)}
        for k, v in sorted(months.items())
    ]) if months else pd.DataFrame()

    # Promise-to-pay summary
    active_proms = [pr for pr in proms if str(pr.get("status") or "").upper() == "ACTIVE"]
    broken_proms = [i for i in pending_invs if bool(i.get("is_broken_promise"))]
    promise_summary = {
        "total": len(proms),
        "active": len(active_proms),
        "broken": len(broken_proms),
        "settled": sum(1 for pr in proms if str(pr.get("status") or "").upper() == "SETTLED"),
        "replaced": sum(1 for pr in proms if str(pr.get("status") or "").upper() == "REPLACED"),
    }

    # Buyer Reliability Grade (A–D) strictly derived from observed ledger signals
    if high_cnt > 0 or len(broken_proms) > 0 or avg_score >= 55 or overdue_share_pct >= 50:
        reliability_grade = "D"
        reliability_label = "D · High Caution"
    elif watch_cnt > 0 or len(overdue_invs) > 0 or avg_score >= 20 or (avg_delay is not None and avg_delay >= 4):
        reliability_grade = "C"
        reliability_label = "C · Watch"
    elif avg_score >= 10 or (avg_delay is not None and avg_delay >= 2):
        reliability_grade = "B"
        reliability_label = "B · Good"
    else:
        reliability_grade = "A"
        reliability_label = "A · Reliable"

    usual_sizes = [float(i["usual_order_size"]) for i in invs if i.get("usual_order_size") not in (None, "") and float(i["usual_order_size"]) > 0]
    typical_order_size = round(sum(usual_sizes) / len(usual_sizes), 2) if usual_sizes else None

    # Customer-specific, strictly evidence-based financial insights
    insights: list[dict[str, str]] = []
    if overdue_invs:
        insights.append({
            "severity": "high",
            "title": "Overdue Exposure",
            "text": (
                f"{len(overdue_invs)} invoice(s) overdue totaling {format_inr(overdue_amount)} "
                f"({overdue_share_pct:.1f}% of open balance). Prioritize immediate follow-up."
            ),
        })
    if broken_proms:
        insights.append({
            "severity": "high",
            "title": "Missed Promise-to-Pay",
            "text": f"{len(broken_proms)} open invoice(s) have passed their promised payment date without full settlement.",
        })
    if partial_invs:
        insights.append({
            "severity": "info",
            "title": "Active Partial Payments",
            "text": (
                f"{len(partial_invs)} invoice(s) have partial payments applied. "
                f"Total paid across all invoices: {format_inr(total_paid)}."
            ),
        })
    if not pays:
        if total_paid > 0:
            insights.append({
                "severity": "info",
                "title": "Imported Paid Balance",
                "text": (
                    f"{format_inr(total_paid)} is reflected as paid from invoice balances, "
                    "though no individual payment receipts have been logged in the payments table yet."
                ),
            })
        else:
            insights.append({
                "severity": "warn" if pending_invs else "info",
                "title": "No Payment History Recorded",
                "text": "No payment receipts have been logged for this customer yet.",
            })
    if max_ratio is not None and max_ratio >= 1.5:
        insights.append({
            "severity": "warn",
            "title": "Unusual Order-Size Spike",
            "text": f"Largest invoice is {max_ratio:.1f}× this customer's usual order size — monitor settlement closely.",
        })
    if avg_delay is not None:
        if avg_delay >= 7:
            insights.append({
                "severity": "high",
                "title": "Historically Slow Payer",
                "text": f"Average past payment delay is {avg_delay:.1f} days (high follow-up risk).",
            })
        elif avg_delay >= 4:
            insights.append({
                "severity": "warn",
                "title": "Moderate Historical Delay",
                "text": f"Average past payment delay is {avg_delay:.1f} days — send pre-due reminders.",
            })
        else:
            insights.append({
                "severity": "ok",
                "title": "Reliable Delay History",
                "text": f"Average past payment delay is {avg_delay:.1f} days (low delay signal).",
            })
    else:
        insights.append({
            "severity": "info",
            "title": "Missing Delay History",
            "text": "Avg Past Delay Days is not recorded for this customer; risk scoring treats it as neutral.",
        })
    if pending_invs:
        largest = max(pending_invs, key=lambda x: float(x.get("outstanding_balance") or 0.0))
        insights.append({
            "severity": "info",
            "title": "Largest Open Invoice",
            "text": f"{largest['id']} holds {format_inr(largest['outstanding_balance'])} open ({largest.get('due_status', '—')}).",
        })
    elif invs:
        insights.append({
            "severity": "ok",
            "title": "Account Fully Settled",
            "text": "All invoices for this customer are completely paid with zero open balance.",
        })

    if risk_tier == "High Risk":
        recommended_action = "Schedule an immediate call to confirm overdue balances and record firm promise-to-pay dates."
    elif risk_tier == "Medium Risk":
        recommended_action = "Send a polite reminder ahead of due dates and monitor open partial balances."
    elif risk_tier == "Settled":
        recommended_action = "No collection action needed; maintain standard credit terms."
    else:
        recommended_action = "Continue with the normal reminder schedule."

    base_profile = {
        "customer": customer_name,
        "profile": {
            "contact_email": str(profile.get("contact_email") or "").strip(),
            "contact_phone": str(profile.get("contact_phone") or "").strip(),
            "notes": str(profile.get("notes") or "").strip(),
            "updated_at": str(profile.get("updated_at") or "").strip(),
        },
        "total_billed": total_billed,
        "total_outstanding": total_outstanding,
        "total_paid": total_paid,
        "logged_payments_total": logged_payments_total,
        "collection_rate_pct": collection_rate,
        "total_invoices": len(invs),
        "pending_count": len(pending_invs),
        "overdue_count": len(overdue_invs),
        "settled_count": len(settled_invs),
        "partial_invoice_count": len(partial_invs),
        "overdue_amount": overdue_amount,
        "overdue_share_pct": overdue_share_pct,
        "avg_risk_score": avg_score,
        "max_risk_score": max_score,
        "risk_tier": risk_tier,
        "reliability_grade": reliability_grade,
        "reliability_label": reliability_label,
        "typical_order_size": typical_order_size,
        "avg_past_delay_days": avg_delay,
        "max_order_size_ratio": max_ratio,
        "recommended_action": recommended_action,
        "pending_invoices": pending_invs,
        "overdue_invoices": overdue_invs,
        "partial_invoices": partial_invs,
        "aging_df": aging_df,
        "receipts_df": pd.DataFrame(receipts_enriched) if receipts_enriched else pd.DataFrame(),
        "payment_trend_df": payment_trend_df,
        "promise_summary": promise_summary,
        "insights": insights,
    }
    base_profile["credit_check"] = evaluate_repeat_order_credit(base_profile)
    return base_profile


def evaluate_repeat_order_credit(
    c360_profile: dict[str, Any],
    order_amount: float | None = None,
) -> dict[str, str]:
    """Compute a transparent repeat-order credit recommendation (Approve / Approve with Advance / Hold)."""
    grade = c360_profile.get("reliability_grade", "C")
    overdue_cnt = int(c360_profile.get("overdue_count") or 0)
    overdue_amt = float(c360_profile.get("overdue_amount") or 0.0)
    broken = int((c360_profile.get("promise_summary") or {}).get("broken") or 0)
    avg_delay = c360_profile.get("avg_past_delay_days")
    typical = c360_profile.get("typical_order_size")
    max_ratio = c360_profile.get("max_order_size_ratio")

    spike_ratio = (float(order_amount) / typical) if (order_amount and order_amount > 0 and typical and typical > 0) else None

    if grade == "D" or overdue_cnt > 0 or broken > 0:
        reasons = []
        if overdue_cnt > 0:
            reasons.append(f"{overdue_cnt} overdue invoice(s) ({format_inr(overdue_amt)})")
        if broken > 0:
            reasons.append(f"{broken} missed promise-to-pay")
        if grade == "D" and not reasons:
            reasons.append("Grade D risk profile")
        return {
            "decision": "Hold",
            "status": "high",
            "reason": "Hold fresh credit dispatch until cleared: " + "; ".join(reasons) + ".",
        }

    if (
        grade == "C"
        or (avg_delay is not None and avg_delay >= 4)
        or (spike_ratio is not None and spike_ratio >= 1.5)
        or (spike_ratio is None and max_ratio is not None and max_ratio >= 1.5)
    ):
        reasons = []
        if spike_ratio is not None and spike_ratio >= 1.5:
            reasons.append(f"proposed order is {spike_ratio:.1f}× usual size")
        if grade == "C":
            reasons.append("Grade C watch profile")
        if avg_delay is not None and avg_delay >= 4:
            reasons.append(f"{avg_delay:.1f}d avg historical delay")
        if not reasons:
            reasons.append("elevated order-size variance")
        return {
            "decision": "Approve with Advance",
            "status": "warn",
            "reason": "Collect 30–50% advance before dispatch (" + "; ".join(reasons) + ").",
        }

    return {
        "decision": "Approve",
        "status": "ok",
        "reason": f"Grade {grade} reliability with zero overdue invoices or missed promises — standard terms approved.",
    }
