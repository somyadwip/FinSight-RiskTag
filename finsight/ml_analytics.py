"""Genuine financial analytics and leakage-free scikit-learn risk modeling.

Never fabricates predictions or claims heuristic rules are trained AI models.
Trains Logistic Regression, Decision Tree, or Random Forest ONLY when sufficient
real labeled historical invoice outcomes exist.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

MIN_SAMPLES_FOR_TRAINING = 20
MIN_PER_CLASS = 5

FEATURE_COLUMNS = [
    "amount",
    "log_amount",
    "avg_past_delay_days",
    "usual_order_size",
    "order_size_ratio",
    "payment_terms_days",
    "due_month",
    "due_dayofweek",
]

FEATURE_LABELS = {
    "amount": "Invoice Amount",
    "log_amount": "Invoice Amount (log scale)",
    "avg_past_delay_days": "Avg Past Delay Days",
    "usual_order_size": "Usual Order Size",
    "order_size_ratio": "Order Size Ratio (Amount / Usual)",
    "payment_terms_days": "Payment Terms (Days)",
    "due_month": "Due Month",
    "due_dayofweek": "Due Day of Week",
}


# ---------------- Descriptive Analytics (100% real app records) ----------------

def compute_portfolio_summary(enriched_invoices: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute real KPIs matching the original Owner Summary & Dashboard."""
    total_invoices = len(enriched_invoices)
    if not enriched_invoices:
        return {
            "total_invoices": 0,
            "open_invoices": 0,
            "settled_invoices": 0,
            "high_count": 0,
            "watch_count": 0,
            "on_track_count": 0,
            "overdue_count": 0,
            "promised_count": 0,
            "total_billed": 0.0,
            "total_received": 0.0,
            "total_outstanding": 0.0,
            "expected_collection": 0.0,
            "high_risk_exposure": 0.0,
            "watch_exposure": 0.0,
            "on_track_exposure": 0.0,
            "overdue_exposure": 0.0,
            "avg_risk_score": 0.0,
            "avg_past_delay": None,
            "collection_rate_pct": 0.0,
        }

    total_billed = sum(float(i.get("amount") or 0) for i in enriched_invoices)
    total_outstanding = sum(float(i.get("outstanding_balance") or 0) for i in enriched_invoices)
    total_received = sum(float(i.get("paid_amount") or 0) for i in enriched_invoices)

    high_count = sum(1 for i in enriched_invoices if i["risk"] == "HIGH")
    watch_count = sum(1 for i in enriched_invoices if i["risk"] == "WATCH")
    on_track_count = sum(1 for i in enriched_invoices if i["risk"] in ("ON-TRACK", "SETTLED"))
    settled_count = sum(1 for i in enriched_invoices if i["risk"] == "SETTLED")
    open_count = total_invoices - settled_count
    overdue_count = sum(1 for i in enriched_invoices if i.get("is_overdue"))
    promised_count = sum(
        1 for i in enriched_invoices if i.get("promise_date") and float(i.get("outstanding_balance") or 0) > 0
    )

    # Exact parity with original index.html renderOwner()
    expected_collection = sum(
        (float(i["outstanding_balance"]) if (i["risk"] == "ON-TRACK" or i.get("promise_date")) else 0.0)
        + float(i.get("paid_amount") or 0)
        for i in enriched_invoices
    )
    high_exposure = sum(float(i["outstanding_balance"]) for i in enriched_invoices if i["risk"] == "HIGH")
    watch_exposure = sum(
        float(i["outstanding_balance"])
        for i in enriched_invoices
        if i["risk"] == "WATCH" and not i.get("promise_date")
    )
    on_track_exposure = sum(
        float(i["outstanding_balance"])
        for i in enriched_invoices
        if i["risk"] != "SETTLED" and (i["risk"] == "ON-TRACK" or i.get("promise_date"))
    )
    overdue_exposure = sum(float(i["outstanding_balance"]) for i in enriched_invoices if i.get("is_overdue"))

    delays = [float(i["avg_past_delay_days"]) for i in enriched_invoices if i.get("avg_past_delay_days") is not None]
    avg_delay = round(sum(delays) / len(delays), 2) if delays else None
    avg_score = round(sum(float(i["score"]) for i in enriched_invoices) / total_invoices, 1)
    collection_rate = (total_received / total_billed * 100.0) if total_billed > 0 else 0.0

    return {
        "total_invoices": total_invoices,
        "open_invoices": open_count,
        "settled_invoices": settled_count,
        "high_count": high_count,
        "watch_count": watch_count,
        "on_track_count": on_track_count,
        "overdue_count": overdue_count,
        "promised_count": promised_count,
        "total_billed": round(total_billed, 2),
        "total_received": round(total_received, 2),
        "total_outstanding": round(total_outstanding, 2),
        "expected_collection": round(expected_collection, 2),
        "high_risk_exposure": round(high_exposure, 2),
        "watch_exposure": round(watch_exposure, 2),
        "on_track_exposure": round(on_track_exposure, 2),
        "overdue_exposure": round(overdue_exposure, 2),
        "avg_risk_score": avg_score,
        "avg_past_delay": avg_delay,
        "collection_rate_pct": round(collection_rate, 1),
    }


def compute_customer_analytics(enriched_invoices: list[dict[str, Any]]) -> pd.DataFrame:
    """Aggregate real customer-level financial and risk metrics."""
    if not enriched_invoices:
        return pd.DataFrame()
    rows: dict[str, dict[str, Any]] = {}
    for inv in enriched_invoices:
        name = inv["customer"]
        entry = rows.setdefault(
            name,
            {
                "Customer": name,
                "Total Invoices": 0,
                "Open Invoices": 0,
                "High Risk": 0,
                "Watch": 0,
                "On-Track": 0,
                "Settled": 0,
                "Overdue Invoices": 0,
                "Total Billed": 0.0,
                "Total Paid": 0.0,
                "Outstanding Balance": 0.0,
                "scores": [],
                "delays": [],
                "ratios": [],
            },
        )
        entry["Total Invoices"] += 1
        if inv["outstanding_balance"] > 0:
            entry["Open Invoices"] += 1
        if inv["risk"] == "HIGH":
            entry["High Risk"] += 1
        elif inv["risk"] == "WATCH":
            entry["Watch"] += 1
        elif inv["risk"] == "SETTLED":
            entry["Settled"] += 1
        else:
            entry["On-Track"] += 1
        if inv.get("is_overdue"):
            entry["Overdue Invoices"] += 1
        entry["Total Billed"] += float(inv["amount"])
        entry["Total Paid"] += float(inv.get("paid_amount") or 0)
        entry["Outstanding Balance"] += float(inv["outstanding_balance"])
        entry["scores"].append(float(inv["score"]))
        if inv.get("avg_past_delay_days") is not None:
            entry["delays"].append(float(inv["avg_past_delay_days"]))
        if inv.get("order_size_ratio") is not None:
            entry["ratios"].append(float(inv["order_size_ratio"]))

    result = []
    for v in rows.values():
        avg_score = round(sum(v["scores"]) / len(v["scores"]), 1) if v["scores"] else 0.0
        avg_delay = round(sum(v["delays"]) / len(v["delays"]), 1) if v["delays"] else None
        avg_ratio = round(sum(v["ratios"]) / len(v["ratios"]), 2) if v["ratios"] else None
        if v["High Risk"] > 0 or avg_score >= 55:
            tier = "High Risk"
        elif v["Watch"] > 0 or avg_score >= 20:
            tier = "Medium Risk"
        elif v["Outstanding Balance"] == 0:
            tier = "Settled"
        else:
            tier = "Low Risk"
        collection_rate = round(v["Total Paid"] / v["Total Billed"] * 100.0, 1) if v["Total Billed"] > 0 else 0.0
        result.append(
            {
                "Customer": v["Customer"],
                "Risk Tier": tier,
                "Avg Risk Score": avg_score,
                "Total Invoices": v["Total Invoices"],
                "Open Invoices": v["Open Invoices"],
                "High Risk": v["High Risk"],
                "Watch": v["Watch"],
                "Overdue Invoices": v["Overdue Invoices"],
                "Total Billed": round(v["Total Billed"], 2),
                "Total Paid": round(v["Total Paid"], 2),
                "Outstanding Balance": round(v["Outstanding Balance"], 2),
                "Collection Rate %": collection_rate,
                "Avg Past Delay Days": avg_delay,
                "Avg Order Size Ratio": avg_ratio,
            }
        )
    df = pd.DataFrame(result)
    return df.sort_values(by=["Avg Risk Score", "Outstanding Balance"], ascending=[False, False]).reset_index(drop=True)


def compute_aging_buckets(enriched_invoices: list[dict[str, Any]]) -> pd.DataFrame:
    """Group open invoice balances into standard receivables aging buckets."""
    buckets = {
        "Overdue > 30 days": {"Count": 0, "Balance": 0.0},
        "Overdue 8–30 days": {"Count": 0, "Balance": 0.0},
        "Overdue 1–7 days": {"Count": 0, "Balance": 0.0},
        "Due in 0–7 days": {"Count": 0, "Balance": 0.0},
        "Due in 8–30 days": {"Count": 0, "Balance": 0.0},
        "Due in > 30 days": {"Count": 0, "Balance": 0.0},
    }
    for inv in enriched_invoices:
        bal = float(inv.get("outstanding_balance") or 0)
        if bal <= 0:
            continue
        d = inv.get("days_until_due")
        if d is None:
            continue
        if d < -30:
            key = "Overdue > 30 days"
        elif d < -7:
            key = "Overdue 8–30 days"
        elif d < 0:
            key = "Overdue 1–7 days"
        elif d <= 7:
            key = "Due in 0–7 days"
        elif d <= 30:
            key = "Due in 8–30 days"
        else:
            key = "Due in > 30 days"
        buckets[key]["Count"] += 1
        buckets[key]["Balance"] += bal

    return pd.DataFrame(
        [{"Bucket": k, "Invoices": v["Count"], "Outstanding Balance": round(v["Balance"], 2)} for k, v in buckets.items()]
    )


def compute_monthly_trends(
    enriched_invoices: list[dict[str, Any]],
    payments: list[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Compute monthly due-amount, billed-amount, and actual received-payment trends."""
    months: dict[str, dict[str, float]] = {}

    for inv in enriched_invoices:
        due = str(inv.get("due_date") or "")[:7]
        if len(due) == 7:
            m = months.setdefault(due, {"Billed": 0.0, "Due": 0.0, "Outstanding": 0.0, "Payments Received": 0.0})
            m["Due"] += float(inv["amount"])
            m["Outstanding"] += float(inv["outstanding_balance"])
        inv_m = str(inv.get("invoice_date") or "")[:7]
        if len(inv_m) == 7:
            m = months.setdefault(inv_m, {"Billed": 0.0, "Due": 0.0, "Outstanding": 0.0, "Payments Received": 0.0})
            m["Billed"] += float(inv["amount"])

    for pay in payments or []:
        pm = str(pay.get("payment_date") or "")[:7]
        if len(pm) == 7:
            m = months.setdefault(pm, {"Billed": 0.0, "Due": 0.0, "Outstanding": 0.0, "Payments Received": 0.0})
            m["Payments Received"] += float(pay["amount"])

    if not months:
        return pd.DataFrame()

    rows = [{"Month": k, **{col: round(val, 2) for col, val in v.items()}} for k, v in sorted(months.items())]
    return pd.DataFrame(rows)


def compute_risk_factor_frequency(enriched_invoices: list[dict[str, Any]]) -> pd.DataFrame:
    """Count how often each heuristic risk factor contributed positive points."""
    counts: dict[str, dict[str, Any]] = {}
    for inv in enriched_invoices:
        for f in inv.get("factors", []):
            name = f["factor"]
            if name == "Partial Payment":
                continue
            entry = counts.setdefault(name, {"Factor": name, "Triggered Count": 0, "Total Points Added": 0})
            if f["points"] > 0:
                entry["Triggered Count"] += 1
                entry["Total Points Added"] += f["points"]
    if not counts:
        return pd.DataFrame()
    total = max(1, len(enriched_invoices))
    rows = [
        {
            **v,
            "Share %": round(v["Triggered Count"] / total * 100.0, 1),
        }
        for v in counts.values()
    ]
    return pd.DataFrame(rows).sort_values("Total Points Added", ascending=False).reset_index(drop=True)


# ---------------- Real ML Risk Prediction Pipeline ----------------

def _extract_pre_due_features(record: dict[str, Any]) -> dict[str, float]:
    """Extract strictly pre-due features (no post-payment / target leakage)."""
    amount = max(0.0, float(record.get("amount") or 0.0))
    usual = record.get("usual_order_size")
    usual_val = float(usual) if usual not in (None, "") and float(usual) > 0 else np.nan
    ratio = (amount / usual_val) if (not np.isnan(usual_val) and usual_val > 0) else np.nan

    avg_delay = record.get("avg_past_delay_days")
    delay_val = float(avg_delay) if avg_delay not in (None, "") else np.nan

    due_str = str(record.get("due_date") or "")[:10]
    inv_str = str(record.get("invoice_date") or "")[:10]
    due_month = np.nan
    due_dow = np.nan
    terms = np.nan
    if due_str:
        try:
            d_due = datetime.strptime(due_str, "%Y-%m-%d").date()
            due_month = float(d_due.month)
            due_dow = float(d_due.weekday())
            if inv_str:
                try:
                    d_inv = datetime.strptime(inv_str, "%Y-%m-%d").date()
                    diff = (d_due - d_inv).days
                    terms = float(diff) if diff >= 0 else np.nan
                except ValueError:
                    pass
        except ValueError:
            pass

    return {
        "amount": amount,
        "log_amount": float(np.log1p(amount)),
        "avg_past_delay_days": delay_val,
        "usual_order_size": usual_val,
        "order_size_ratio": ratio,
        "payment_terms_days": terms,
        "due_month": due_month,
        "due_dayofweek": due_dow,
    }


def collect_labeled_training_data(
    invoices: list[dict[str, Any]],
    historical_outcomes: list[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Gather ONLY genuine labeled settled records (zero synthetic rows).

    Sources:
      1. Uploaded historical outcomes table (with real Actual Paid Date / Delay Days / Is Late).
      2. Active invoices that have been actually settled WITH a recorded actual_paid_date.
    """
    rows: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    for h in historical_outcomes or []:
        key = f"hist:{h.get('invoice_id')}:{h.get('due_date')}"
        if key in seen_keys:
            continue
        seen_keys.add(key)
        feats = _extract_pre_due_features(h)
        feats["is_late"] = int(h["is_late"])
        raw_dd = h.get("payment_delay_days")
        if raw_dd not in (None, ""):
            feats["payment_delay_days"] = float(raw_dd)
        elif h.get("actual_paid_date") and h.get("due_date"):
            try:
                d_due = datetime.strptime(str(h["due_date"])[:10], "%Y-%m-%d").date()
                d_paid = datetime.strptime(str(h["actual_paid_date"])[:10], "%Y-%m-%d").date()
                feats["payment_delay_days"] = float((d_paid - d_due).days)
            except ValueError:
                feats["payment_delay_days"] = np.nan
        else:
            feats["payment_delay_days"] = np.nan
        feats["source"] = "historical_upload"
        feats["invoice_id"] = str(h.get("invoice_id") or "")
        rows.append(feats)

    for inv in invoices:
        actual = str(inv.get("actual_paid_date") or "").strip()
        due = str(inv.get("due_date") or "").strip()
        if not actual or not due or float(inv.get("outstanding_balance") or 0) > 0:
            continue
        try:
            d_due = datetime.strptime(due[:10], "%Y-%m-%d").date()
            d_paid = datetime.strptime(actual[:10], "%Y-%m-%d").date()
        except ValueError:
            continue
        key = f"active:{inv['id']}:{due}"
        if key in seen_keys:
            continue
        seen_keys.add(key)
        feats = _extract_pre_due_features(inv)
        delay_val = float((d_paid - d_due).days)
        feats["is_late"] = 1 if delay_val > 0 else 0
        feats["payment_delay_days"] = delay_val
        feats["source"] = "settled_invoice"
        feats["invoice_id"] = str(inv["id"])
        rows.append(feats)

    return pd.DataFrame(rows)


def check_ml_eligibility(labeled_df: pd.DataFrame) -> dict[str, Any]:
    """Verify whether real labeled data is sufficient for honest ML training."""
    n = len(labeled_df)
    if n == 0:
        return {
            "eligible": False,
            "n_samples": 0,
            "class_counts": {0: 0, 1: 0},
            "reason": (
                "No labeled historical payment outcomes are available yet. The current open invoices "
                "cannot be used as ground truth because they have not been settled yet. "
                "Record real invoice settlements with actual payment dates, or upload a historical "
                "paid-invoices CSV with 'Actual Paid Date', 'Payment Delay Days', or 'Is Late'."
            ),
        }

    counts = labeled_df["is_late"].value_counts().to_dict()
    c0 = int(counts.get(0, 0))
    c1 = int(counts.get(1, 0))

    if n < MIN_SAMPLES_FOR_TRAINING:
        return {
            "eligible": False,
            "n_samples": n,
            "class_counts": {0: c0, 1: c1},
            "reason": (
                f"Only {n} labeled settled record(s) found (minimum required: {MIN_SAMPLES_FOR_TRAINING}). "
                "Training a model on fewer samples would produce unreliable metrics."
            ),
        }
    if c0 < MIN_PER_CLASS or c1 < MIN_PER_CLASS:
        return {
            "eligible": False,
            "n_samples": n,
            "class_counts": {0: c0, 1: c1},
            "reason": (
                f"Insufficient class balance ({c0} on-time, {c1} late; minimum {MIN_PER_CLASS} per class required). "
                "Both on-time and late payment outcomes are needed to evaluate a classifier honestly."
            ),
        }
    return {
        "eligible": True,
        "n_samples": n,
        "class_counts": {0: c0, 1: c1},
        "reason": "Sufficient real historical data available for training and evaluation.",
    }


def _build_pipeline(algorithm: str, random_state: int = 42) -> Pipeline:
    if algorithm == "Logistic Regression":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)),
        ])
    if algorithm == "Decision Tree":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DecisionTreeClassifier(max_depth=4, min_samples_leaf=3, class_weight="balanced", random_state=random_state)),
        ])
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(n_estimators=150, max_depth=6, min_samples_leaf=2, class_weight="balanced", random_state=random_state)),
    ])


def train_and_evaluate_model(
    labeled_df: pd.DataFrame,
    algorithm: str = "Random Forest",
    test_size: float = 0.25,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train and evaluate a leakage-free classifier on real labeled outcomes."""
    elig = check_ml_eligibility(labeled_df)
    if not elig["eligible"]:
        raise ValueError(elig["reason"])

    usable_cols = [c for c in FEATURE_COLUMNS if labeled_df[c].notna().any()]
    if not usable_cols:
        raise ValueError("No valid numeric features were found in the labeled dataset.")

    X = labeled_df[usable_cols].copy()
    y = labeled_df["is_late"].astype(int).values

    # Stratified split guarantees both classes appear in train & test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    pipe = _build_pipeline(algorithm, random_state=random_state)
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") else None

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    auc = float(roc_auc_score(y_test, y_proba)) if (y_proba is not None and len(np.unique(y_test)) == 2) else None
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()

    # Cross-validation F1 on full dataset (leakage-free via Pipeline!)
    min_cls = int(np.bincount(y).min())
    cv_splits = min(5, min_cls)
    cv_f1 = None
    if cv_splits >= 2:
        cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
        cv_scores = cross_val_score(
            _build_pipeline(algorithm, random_state=random_state), X, y, cv=cv, scoring="f1"
        )
        cv_f1 = float(np.mean(cv_scores))

    # Global feature importances / standardized coefficients
    model = pipe.named_steps["model"]
    if algorithm == "Logistic Regression":
        raw_imp = np.abs(model.coef_[0])
        signed = model.coef_[0]
    else:
        raw_imp = model.feature_importances_
        signed = model.feature_importances_
    total_imp = float(np.sum(raw_imp)) or 1.0
    importances = sorted(
        [
            {
                "feature": col,
                "label": FEATURE_LABELS.get(col, col),
                "importance": round(float(val) / total_imp * 100.0, 2),
                "direction": "increases delay risk" if (algorithm == "Logistic Regression" and float(s) > 0) else (
                    "reduces delay risk" if (algorithm == "Logistic Regression" and float(s) < 0) else "importance"
                ),
            }
            for col, val, s in zip(usable_cols, raw_imp, signed)
        ],
        key=lambda x: -x["importance"],
    )

    # Model-agnostic Permutation Importance on holdout set (honest, leakage-free)
    perm_items: list[dict[str, Any]] = []
    try:
        perm = permutation_importance(
            pipe, X_test, y_test, n_repeats=8, random_state=random_state, scoring="f1"
        )
        perm_items = sorted(
            [
                {
                    "feature": col,
                    "label": FEATURE_LABELS.get(col, col),
                    "mean_drop": round(float(m), 4),
                    "std": round(float(s), 4),
                }
                for col, m, s in zip(usable_cols, perm.importances_mean, perm.importances_std)
            ],
            key=lambda x: -x["mean_drop"],
        )
    except Exception:
        perm_items = []

    train_medians = X_train.median().to_dict()
    train_stds = X_train.std().replace(0, 1.0).fillna(1.0).to_dict()

    return {
        "algorithm": algorithm,
        "pipeline": pipe,
        "usable_features": usable_cols,
        "train_medians": {k: float(v) if pd.notna(v) else 0.0 for k, v in train_medians.items()},
        "train_stds": {k: float(v) if pd.notna(v) else 1.0 for k, v in train_stds.items()},
        "n_total": int(len(labeled_df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "class_counts": elig["class_counts"],
        "metrics": {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "roc_auc": round(auc, 4) if auc is not None else None,
            "cv_f1": round(cv_f1, 4) if cv_f1 is not None else None,
            "cv_folds": cv_splits if cv_splits >= 2 else 0,
        },
        "confusion_matrix": cm,
        "feature_importances": importances,
        "permutation_importances": perm_items,
        "explainability_method": "Exact Linear Log-Odds + Permutation Importance"
        if algorithm == "Logistic Regression"
        else "Tree Feature Importance + Holdout Permutation Importance + Median Attribution",
    }


def predict_open_invoices(
    model_bundle: dict[str, Any],
    enriched_invoices: list[dict[str, Any]],
) -> pd.DataFrame:
    """Apply a genuinely trained ML pipeline to open invoices with explanations."""
    open_invs = [i for i in enriched_invoices if float(i.get("outstanding_balance") or 0) > 0]
    if not open_invs:
        return pd.DataFrame()

    cols = model_bundle["usable_features"]
    pipe: Pipeline = model_bundle["pipeline"]
    algo = model_bundle["algorithm"]

    X_open = pd.DataFrame([{c: _extract_pre_due_features(inv).get(c, np.nan) for c in cols} for inv in open_invs])
    probs = pipe.predict_proba(X_open)[:, 1]
    preds = (probs >= 0.5).astype(int)

    # Per-invoice local driver explanations
    local_reasons: list[str] = []
    if algo == "Logistic Regression":
        imp = pipe.named_steps["imputer"]
        scl = pipe.named_steps["scaler"]
        clf = pipe.named_steps["model"]
        Z = scl.transform(imp.transform(X_open))
        contrib = Z * clf.coef_[0]
        for row_idx in range(len(open_invs)):
            top_i = int(np.argmax(np.abs(contrib[row_idx])))
            direction = "raises" if contrib[row_idx, top_i] > 0 else "lowers"
            local_reasons.append(f"{FEATURE_LABELS.get(cols[top_i], cols[top_i])} {direction} late-payment odds")
    else:
        imp_map = {item["feature"]: item["importance"] / 100.0 for item in model_bundle["feature_importances"]}
        meds = model_bundle.get("train_medians", {})
        stds = model_bundle.get("train_stds", {})
        for row_idx in range(len(open_invs)):
            best_feat = None
            best_score = -1.0
            best_note = ""
            for col in cols:
                val = X_open.iloc[row_idx][col]
                if pd.isna(val):
                    continue
                med = meds.get(col, 0.0)
                sd = stds.get(col, 1.0) or 1.0
                z = (float(val) - med) / sd
                weight = imp_map.get(col, 0.01) * abs(z)
                if weight > best_score:
                    best_score = weight
                    best_feat = FEATURE_LABELS.get(col, col)
                    rel = "above" if z >= 0 else "below"
                    best_note = f"{best_feat} ({float(val):.1f}) is {rel} training median ({med:.1f})"
            local_reasons.append(best_note or "Driven by overall historical feature profile")

    rows = []
    for inv, prob, pred, reason in zip(open_invs, probs, preds, local_reasons):
        rows.append(
            {
                "Invoice ID": inv["id"],
                "Customer": inv["customer"],
                "Outstanding Balance": inv["outstanding_balance"],
                "Rule-Based Score": inv["score"],
                "Rule-Based Tag": inv["risk_tier"],
                "ML Late Probability %": round(float(prob) * 100.0, 1),
                "ML Predicted Class": "Likely Late" if pred == 1 else "Likely On-Time",
                "Primary ML Driver": reason,
            }
        )
    return pd.DataFrame(rows).sort_values("ML Late Probability %", ascending=False).reset_index(drop=True)


# ---------------- Payment Delay Days Regression ----------------

def check_delay_regression_eligibility(labeled_df: pd.DataFrame) -> dict[str, Any]:
    """Check whether enough real numeric payment-delay records exist for regression."""
    if labeled_df.empty or "payment_delay_days" not in labeled_df.columns:
        return {
            "eligible": False,
            "n_samples": 0,
            "reason": "No actual payment delay day counts are available yet. Provide 'Actual Paid Date' or 'Payment Delay Days'.",
        }
    valid = labeled_df["payment_delay_days"].dropna()
    n = int(len(valid))
    if n < MIN_SAMPLES_FOR_TRAINING:
        return {
            "eligible": False,
            "n_samples": n,
            "reason": f"Only {n} record(s) have numeric payment delay days (minimum required: {MIN_SAMPLES_FOR_TRAINING}).",
        }
    if valid.nunique() < 2:
        return {
            "eligible": False,
            "n_samples": n,
            "reason": "All records have the same payment delay value; variance is needed for regression.",
        }
    return {
        "eligible": True,
        "n_samples": n,
        "reason": "Sufficient real numeric delay records available for regression.",
    }


def _build_regressor_pipeline(algorithm: str, random_state: int = 42) -> Pipeline:
    if algorithm == "Ridge Regression":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ])
    if algorithm == "Decision Tree":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DecisionTreeRegressor(max_depth=4, min_samples_leaf=3, random_state=random_state)),
        ])
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(n_estimators=150, max_depth=6, min_samples_leaf=2, random_state=random_state)),
    ])


def train_and_evaluate_delay_regressor(
    labeled_df: pd.DataFrame,
    algorithm: str = "Random Forest",
    test_size: float = 0.25,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train a leakage-free regression model to predict expected payment delay days."""
    elig = check_delay_regression_eligibility(labeled_df)
    if not elig["eligible"]:
        raise ValueError(elig["reason"])

    sub = labeled_df.dropna(subset=["payment_delay_days"]).copy()
    usable_cols = [c for c in FEATURE_COLUMNS if sub[c].notna().any()]
    if not usable_cols:
        raise ValueError("No valid numeric features available for delay regression.")

    X = sub[usable_cols].copy()
    y = sub["payment_delay_days"].astype(float).values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    pipe = _build_regressor_pipeline(algorithm, random_state=random_state)
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred)) if len(y_test) >= 2 else None

    cv_splits = min(5, max(2, len(sub) // 6))
    cv_mae = None
    if len(sub) >= 12:
        cv = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
        scores = cross_val_score(
            _build_regressor_pipeline(algorithm, random_state=random_state),
            X,
            y,
            cv=cv,
            scoring="neg_mean_absolute_error",
        )
        cv_mae = float(-np.mean(scores))

    return {
        "algorithm": algorithm,
        "pipeline": pipe,
        "usable_features": usable_cols,
        "n_total": int(len(sub)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "metrics": {
            "mae": round(mae, 2),
            "rmse": round(rmse, 2),
            "r2": round(r2, 4) if r2 is not None else None,
            "cv_mae": round(cv_mae, 2) if cv_mae is not None else None,
            "cv_folds": cv_splits if cv_mae is not None else 0,
        },
    }


def predict_delay_days(
    reg_bundle: dict[str, Any],
    enriched_invoices: list[dict[str, Any]],
) -> pd.DataFrame:
    """Predict expected payment delay days for open invoices using a trained regressor."""
    open_invs = [i for i in enriched_invoices if float(i.get("outstanding_balance") or 0) > 0]
    if not open_invs:
        return pd.DataFrame()
    cols = reg_bundle["usable_features"]
    pipe: Pipeline = reg_bundle["pipeline"]
    X_open = pd.DataFrame([{c: _extract_pre_due_features(inv).get(c, np.nan) for c in cols} for inv in open_invs])
    preds = pipe.predict(X_open)
    rows = []
    for inv, d in zip(open_invs, preds):
        est = round(float(d), 1)
        rows.append(
            {
                "Invoice ID": inv["id"],
                "Customer": inv["customer"],
                "Due Date": inv["due_date"],
                "Predicted Delay (Days)": est,
                "Outlook": "Late" if est > 0.5 else ("Early" if est < -0.5 else "On-Time"),
            }
        )
    return pd.DataFrame(rows).sort_values("Predicted Delay (Days)", ascending=False).reset_index(drop=True)
