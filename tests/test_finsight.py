"""Comprehensive automated test suite for FinSight RiskTag v2."""

from __future__ import annotations

import os
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from finsight.config import demo_invoice_dicts, format_inr
from finsight.csv_utils import (
    CSVValidationError,
    build_monthly_summary_excel,
    export_invoices_csv_bytes,
    generate_sample_csv_bytes,
    parse_and_validate_invoices_csv,
    parse_and_validate_invoices_file,
    parse_historical_outcomes_csv,
)
from finsight.database import FinSightDatabase
from finsight.intelligence import (
    build_customer_360_profile,
    build_explained_priority_queue,
    build_risk_heatmap_matrix,
    compute_business_performance_score,
    compute_cash_flow_forecast,
    compute_min_payment_to_clear_high_risk,
    compute_standard_aging,
    evaluate_repeat_order_credit,
    run_data_quality_audit,
    simulate_invoice_risk,
)
from finsight.ml_analytics import (
    check_delay_regression_eligibility,
    check_ml_eligibility,
    collect_labeled_training_data,
    compute_aging_buckets,
    compute_customer_analytics,
    compute_monthly_trends,
    compute_portfolio_summary,
    compute_risk_factor_frequency,
    predict_delay_days,
    predict_open_invoices,
    train_and_evaluate_delay_regressor,
    train_and_evaluate_model,
)
from finsight.pdf_reports import (
    build_business_risk_pdf,
    build_customer_risk_pdf,
    build_invoice_risk_pdf,
    build_monthly_summary_pdf,
)
from finsight.risk_engine import (
    collection_priority_queue,
    enrich_invoices,
    generate_reminder_message,
    generate_smart_alerts,
    score_invoice,
    whatsapp_reminder_url,
)


REF_DATE = date(2026, 12, 26)


def test_format_inr():
    assert format_inr(0) == "₹0"
    assert format_inr(999) == "₹999"
    assert format_inr(80000) == "₹80,000"
    assert format_inr(1234567.5) == "₹12,34,567.5"
    assert format_inr(-5000) == "-₹5,000"


def test_risk_scoring_parity_with_original():
    demo = demo_invoice_dicts()
    enriched = enrich_invoices(demo, reference_date=REF_DATE)
    by_id = {i["id"]: i for i in enriched}

    # Exact parity check against baseline scoring on 2026-12-26
    assert by_id["INV-104"]["score"] == 90
    assert by_id["INV-104"]["risk"] == "HIGH"
    assert by_id["INV-108"]["score"] == 90
    assert by_id["INV-108"]["risk"] == "HIGH"
    assert by_id["INV-105"]["score"] == 37
    assert by_id["INV-105"]["risk"] == "WATCH"
    assert by_id["INV-109"]["score"] == 37
    assert by_id["INV-109"]["risk"] == "WATCH"
    assert by_id["INV-106"]["risk"] == "ON-TRACK"

    high_cnt = sum(1 for i in enriched if i["risk"] == "HIGH")
    watch_cnt = sum(1 for i in enriched if i["risk"] == "WATCH")
    on_cnt = sum(1 for i in enriched if i["risk"] == "ON-TRACK")
    assert (high_cnt, watch_cnt, on_cnt) == (2, 2, 15)


def test_partial_payment_and_settlement_scoring():
    inv = {
        "id": "INV-X",
        "customer": "Acme",
        "amount": 100000,
        "outstanding_balance": 60000,
        "due_date": "2026-12-20",
        "avg_past_delay_days": 10,
        "usual_order_size": 50000,
    }
    res = score_invoice(inv, reference_date=REF_DATE)
    assert res["base_risk"] == "HIGH"
    assert res["risk"] == "WATCH"
    assert res["display_tag"] == "WATCH • PARTIAL PAID"
    assert res["partial_paid"] is True

    inv["outstanding_balance"] = 0
    res_settled = score_invoice(inv, reference_date=REF_DATE)
    assert res_settled["risk"] == "SETTLED"
    assert res_settled["due_status"] == "Settled"


def test_database_persistence_across_reopen(tmp_path: Path):
    db_file = tmp_path / "test_finsight.db"
    db1 = FinSightDatabase(db_path=db_file)
    assert db1.ensure_seeded() is True
    assert len(db1.list_invoices()) == 19

    # Save promise and partial payment
    db1.save_promise("INV-104", "2027-01-05", note="Confirmed on call")
    updated = db1.record_payment("INV-104", 30000, "UPI", "2026-12-26", reference="UPI-123")
    assert updated["outstanding_balance"] == 50000
    assert updated["paid_amount"] == 30000

    # Full settlement records actual_paid_date
    settled = db1.record_payment("INV-105", 45000, "NEFT", "2026-12-26", reference="NEFT-999")
    assert settled["outstanding_balance"] == 0
    assert settled["actual_paid_date"] == "2026-12-26"

    # Reopen brand-new DB instance simulating app restart
    db2 = FinSightDatabase(db_path=db_file)
    inv104 = db2.get_invoice("INV-104")
    assert inv104 is not None
    assert inv104["promise_date"] == "2027-01-05"
    assert inv104["outstanding_balance"] == 50000
    assert len(db2.list_payments("INV-104")) == 1
    assert len(db2.list_promises("INV-104")) == 1

    inv105 = db2.get_invoice("INV-105")
    assert inv105["actual_paid_date"] == "2026-12-26"

    # Validation guard: reject overpayment
    with pytest.raises(ValueError, match="exceeds"):
        db2.record_payment("INV-104", 60000, "Cash", "2026-12-26")

    # Backup JSON contains records
    assert "INV-104" in db2.export_backup_json()


def test_csv_roundtrip_and_validation():
    sample = generate_sample_csv_bytes()
    parsed = parse_and_validate_invoices_csv(sample, filename="sample.csv")
    assert len(parsed["records"]) == 19

    # Export roundtrip
    enriched = enrich_invoices(parsed["records"], reference_date=REF_DATE)
    exported = export_invoices_csv_bytes(enriched)
    reparsed = parse_and_validate_invoices_csv(exported, filename="export.csv")
    assert len(reparsed["records"]) == 19

    # Missing required columns
    with pytest.raises(CSVValidationError) as exc_info:
        parse_and_validate_invoices_csv("Foo,Bar\n1,2\n", filename="bad.csv")
    assert "Invoice ID" in exc_info.value.missing_columns

    # Duplicate ID within file
    dup_csv = (
        "Invoice ID,Customer,Amount,Due Date,Outstanding Balance\n"
        "INV-1,Acme,1000,2026-12-30,1000\n"
        "INV-1,Acme,2000,2026-12-31,2000\n"
    )
    with pytest.raises(CSVValidationError) as dup_exc:
        parse_and_validate_invoices_csv(dup_csv, filename="dup.csv")
    assert any("Duplicate" in err for err in dup_exc.value.row_errors)

    # Duplicate against existing DB
    res_db = parse_and_validate_invoices_csv(
        "Invoice ID,Customer,Amount,Due Date,Outstanding Balance\nINV-1,Acme,1000,2026-12-30,1000\n",
        filename="one.csv",
        existing_ids_lower={"inv-1"},
    )
    assert res_db["duplicate_in_db"] == ["INV-1"]

    # Invalid balance > amount
    bad_bal = (
        "Invoice ID,Customer,Amount,Due Date,Outstanding Balance\n"
        "INV-2,Beta,1000,2026-12-30,1500\n"
    )
    with pytest.raises(CSVValidationError):
        parse_and_validate_invoices_csv(bad_bal, filename="bad_bal.csv")

    # Wrong extension
    with pytest.raises(CSVValidationError, match=r"\.csv"):
        parse_and_validate_invoices_csv(sample, filename="data.xlsx")


def test_smart_alerts_and_messages():
    demo = enrich_invoices(demo_invoice_dicts(), reference_date=REF_DATE)
    demo[0]["promise_date"] = "2026-12-20"  # Broken promise
    demo = enrich_invoices(demo, reference_date=REF_DATE)
    alerts = generate_smart_alerts(demo, reminder_window_days=7)
    assert len(alerts["overdue"]) == 2
    assert len(alerts["broken_promises"]) == 1
    assert len(alerts["upcoming"]) >= 2

    msg = generate_reminder_message(demo[0], tone="overdue")
    assert demo[0]["customer"] in msg and demo[0]["id"] in msg

    q = collection_priority_queue(demo)
    assert q[0]["id"] == demo[0]["id"]  # Broken promise boosted to top


def test_ml_honest_guardrail_and_real_training():
    # 1. Demo open invoices have NO settled outcomes -> MUST refuse training
    demo = demo_invoice_dicts()
    labeled_empty = collect_labeled_training_data(demo, [])
    elig = check_ml_eligibility(labeled_empty)
    assert elig["eligible"] is False
    with pytest.raises(ValueError):
        train_and_evaluate_model(labeled_empty)

    # 2. Construct a clearly labeled test CSV fixture (used ONLY inside unit test)
    rows = []
    base = date(2025, 1, 1)
    for i in range(40):
        due = base + timedelta(days=i * 5)
        is_late = 1 if i % 2 == 0 else 0
        paid = due + timedelta(days=(8 + (i % 4)) if is_late else -(i % 3))
        avg_delay = 9 if is_late else 1
        amt = 80000 if is_late else 25000
        usual = 40000 if is_late else 25000
        rows.append(
            f"HIST-{i},Cust {i % 6},{amt},{due.isoformat()},{(due - timedelta(days=30)).isoformat()},"
            f"{paid.isoformat()},{avg_delay},{usual}"
        )
    csv_text = (
        "Invoice ID,Customer,Amount,Due Date,Invoice Date,Actual Paid Date,Avg Past Delay Days,Usual Order Size\n"
        + "\n".join(rows)
    )
    hist_records = parse_historical_outcomes_csv(csv_text, filename="hist.csv")
    assert len(hist_records) == 40
    labeled_df = collect_labeled_training_data([], hist_records)
    assert check_ml_eligibility(labeled_df)["eligible"] is True

    enriched_open = enrich_invoices(demo, reference_date=REF_DATE)
    for algo in ("Random Forest", "Logistic Regression", "Decision Tree"):
        bundle = train_and_evaluate_model(labeled_df, algorithm=algo, test_size=0.25)
        assert bundle["metrics"]["accuracy"] >= 0.7
        assert len(bundle["feature_importances"]) > 0
        preds = predict_open_invoices(bundle, enriched_open)
        assert len(preds) == 19
        assert "ML Late Probability %" in preds.columns


def test_pdf_reports_generate_valid_bytes():
    enriched = enrich_invoices(demo_invoice_dicts(), reference_date=REF_DATE)
    summary = compute_portfolio_summary(enriched)
    cust_df = compute_customer_analytics(enriched)
    monthly_df = compute_monthly_trends(enriched, [])
    aging_df = compute_aging_buckets(enriched)
    fac_df = compute_risk_factor_frequency(enriched)
    assert not cust_df.empty and not monthly_df.empty and not aging_df.empty and not fac_df.empty

    p1 = build_invoice_risk_pdf(enriched[0], payments=[{"payment_date": "2026-12-25", "amount": 10000, "mode": "UPI", "reference": "REF1"}])
    p2 = build_customer_risk_pdf("Party A", [i for i in enriched if i["customer"] == "Party A"])
    p3 = build_business_risk_pdf(summary, enriched, cust_df)
    p4 = build_monthly_summary_pdf("2026-12", enriched, [], monthly_df)

    for pdf_bytes in (p1, p2, p3, p4):
        assert isinstance(pdf_bytes, bytes)
        assert pdf_bytes.startswith(b"%PDF-")
        assert len(pdf_bytes) > 5000


def test_empty_dataset_resilience():
    assert compute_portfolio_summary([])["total_invoices"] == 0
    assert compute_customer_analytics([]).empty
    assert compute_monthly_trends([]).empty
    assert compute_risk_factor_frequency([]).empty
    p_empty = build_business_risk_pdf(compute_portfolio_summary([]), [], pd.DataFrame())
    assert p_empty.startswith(b"%PDF-")


def test_streamlit_app_all_pages_smoke(tmp_path: Path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    db_file = tmp_path / "apptest.db"
    monkeypatch.setenv("FINSIGHT_DB_PATH", str(db_file))

    app_path = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception, f"Dashboard exception: {at.exception}"

    expected_pages = [
        "Overview & Import",
        "Invoice Risk",
        "What-If Simulator",
        "Customer 360°",
        "Payment & Promise Tracker",
        "Owner Summary & Reports",
        "Feedback",
    ]
    assert list(at.sidebar.radio[0].options) == expected_pages

    for p in expected_pages:
        at.sidebar.radio[0].set_value(p).run()
        assert not at.exception, f"Exception on page {p}: {at.exception}"

    # Verify Reset Demo button works cleanly from sidebar
    reset_btn = at.sidebar.button(key="sidebar_reset_demo")
    reset_btn.click().run()
    assert not at.exception
    assert at.session_state["nav_page"] == "Overview & Import"


def test_json_backup_restore_roundtrip(tmp_path: Path):
    db_file = tmp_path / "backup_src.db"
    db1 = FinSightDatabase(db_path=db_file)
    db1.ensure_seeded()
    db1.update_customer_profile("Party A", email="accounts@partya.example", phone="+91-9000000000", notes="VIP account")
    db1.save_promise("INV-104", "2027-01-10", note="Promised after review")
    db1.record_payment("INV-104", 20000, "NEFT", "2026-12-26", reference="REF-BKP-1")
    db1.update_setting("high_risk_threshold", "60")
    backup_json = db1.export_backup_json()

    # Reject invalid JSON backup
    with pytest.raises(ValueError, match="not a valid"):
        db1.restore_backup_json('{"hello": "world"}')

    # Restore into a brand-new database
    db2 = FinSightDatabase(db_path=tmp_path / "backup_dst.db")
    counts = db2.restore_backup_json(backup_json)
    assert counts["invoices"] == 19
    assert counts["payments"] == 1
    assert counts["promises"] == 1
    assert db2.get_invoice("INV-104")["outstanding_balance"] == 60000
    assert db2.get_invoice("INV-104")["promise_date"] == "2027-01-10"
    assert db2.get_settings()["high_risk_threshold"] == "60"
    custs = {c["name"]: c for c in db2.list_customers()}
    assert custs["Party A"]["contact_email"] == "accounts@partya.example"


def test_csv_unquoted_indian_currency_and_dmy_dates():
    raw = (
        "Invoice ID,Customer,Amount,Due Date,Outstanding Balance\n"
        "INV-900,Party Z,₹1,20,000,15/01/2027,₹1,20,000\n"
    )
    res = parse_and_validate_invoices_csv(raw, filename="indian.csv")
    assert len(res["records"]) == 1
    rec = res["records"][0]
    assert rec["amount"] == 120000.0
    assert rec["outstanding_balance"] == 120000.0
    assert rec["due_date"] == "2027-01-15"


def test_delay_regression_and_local_explanations():
    # Insufficient data guard
    demo = demo_invoice_dicts()
    empty_df = collect_labeled_training_data(demo, [])
    assert check_delay_regression_eligibility(empty_df)["eligible"] is False

    rows = []
    base = date(2025, 2, 1)
    for i in range(40):
        due = base + timedelta(days=i * 4)
        delay = (8 + (i % 5)) if i % 2 == 0 else (-(i % 3))
        paid = due + timedelta(days=delay)
        avg_delay = 9 if i % 2 == 0 else 1
        amt = 85000 if i % 2 == 0 else 22000
        usual = 42000 if i % 2 == 0 else 22000
        rows.append(
            f"REG-{i},Cust {i % 5},{amt},{due.isoformat()},{(due - timedelta(days=30)).isoformat()},"
            f"{paid.isoformat()},{avg_delay},{usual}"
        )
    csv_text = (
        "Invoice ID,Customer,Amount,Due Date,Invoice Date,Actual Paid Date,Avg Past Delay Days,Usual Order Size\n"
        + "\n".join(rows)
    )
    hist = parse_historical_outcomes_csv(csv_text, filename="reg.csv")
    labeled_df = collect_labeled_training_data([], hist)
    assert check_delay_regression_eligibility(labeled_df)["eligible"] is True

    enriched_open = enrich_invoices(demo, reference_date=REF_DATE)
    for reg_algo in ("Random Forest", "Ridge Regression", "Decision Tree"):
        rb = train_and_evaluate_delay_regressor(labeled_df, algorithm=reg_algo)
        assert rb["metrics"]["mae"] >= 0
        preds = predict_delay_days(rb, enriched_open)
        assert len(preds) == 19
        assert "Predicted Delay (Days)" in preds.columns

    # Verify non-generic per-invoice driver text for Random Forest
    clf_b = train_and_evaluate_model(labeled_df, algorithm="Random Forest")
    clf_preds = predict_open_invoices(clf_b, enriched_open)
    assert clf_preds["Primary ML Driver"].str.contains("median").any()


def test_streamlit_interactive_payment_and_promise_persistence(tmp_path: Path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    db_file = tmp_path / "interactive.db"
    monkeypatch.setenv("FINSIGHT_DB_PATH", str(db_file))
    app_path = str(Path(__file__).resolve().parent.parent / "app.py")

    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    at.sidebar.radio[0].set_value("Payment & Promise Tracker").run()
    assert not at.exception

    # Record a partial payment of 10000 on the first open invoice
    selected_before = at.selectbox(key="pay_single_invoice_select").value
    at.number_input(key="pay_single_amount").set_value(10000.0)
    at.button(key="btn_save_single_payment").click().run()
    assert not at.exception

    # Confirm persisted directly in SQLite after restart simulation
    reopened = FinSightDatabase(db_path=db_file)
    inv = reopened.get_invoice(selected_before)
    assert inv is not None
    assert inv["paid_amount"] == 10000.0
    assert inv["outstanding_balance"] == inv["amount"] - 10000.0
    assert len(reopened.list_payments(selected_before)) == 1

    # Also test Simulate Invalid CSV + Retry/Clear Error + Jump from Invoice Risk
    at.sidebar.radio[0].set_value("Overview & Import").run()
    at.button(key="btn_simulate_invalid_csv").click().run()
    assert not at.exception
    assert at.error
    at.button(key="btn_retry_clear_error").click().run()
    assert not at.exception
    assert not at.error

    at.sidebar.radio[0].set_value("Invoice Risk").run()
    at.pills(key="inv_risk_filter_pill").set_value("High Risk").run()
    assert not at.exception
    assert any("Technical ML Validation (Model Health)" in ex.label for ex in at.expander)
    at.button(key="btn_jump_payment_tracker").click().run()
    assert not at.exception
    assert at.session_state["nav_page"] == "Payment & Promise Tracker"

    # Test V2.1 quick-fill presets and FIFO mode selector card
    at.button(key="btn_preset_30").click().run()
    assert not at.exception
    assert at.number_input(key="pay_single_amount").value > 0

    at.button(key="btn_mode_fifo").click().run()
    assert not at.exception
    assert at.session_state["pay_alloc_mode"] == "On-Account Lump-Sum (FIFO)"

    # Test Owner Summary Close Friday's Gap checkboxes & Notify Staff
    at.sidebar.radio[0].set_value("Owner Summary & Reports").run()
    assert not at.exception
    if at.checkbox:
        at.checkbox[0].check().run()
        assert not at.exception


def test_standard_aging_forecast_simulator_and_heatmap():
    demo = enrich_invoices(demo_invoice_dicts(), reference_date=REF_DATE)
    # Add synthetic overdue spread for testing 31-60, 61-90, 90+ buckets
    extra = [
        {"id": "A-45", "customer": "Late 45", "amount": 10000, "outstanding_balance": 10000, "due_date": (REF_DATE - timedelta(days=45)).isoformat(), "avg_past_delay_days": 15, "usual_order_size": 10000},
        {"id": "A-75", "customer": "Late 75", "amount": 20000, "outstanding_balance": 20000, "due_date": (REF_DATE - timedelta(days=75)).isoformat(), "avg_past_delay_days": 20, "usual_order_size": 10000},
        {"id": "A-110", "customer": "Late 110", "amount": 30000, "outstanding_balance": 30000, "due_date": (REF_DATE - timedelta(days=110)).isoformat(), "avg_past_delay_days": 30, "usual_order_size": 10000},
    ]
    all_enr = enrich_invoices(demo + extra, reference_date=REF_DATE)

    aging = compute_standard_aging(all_enr, reference_date=REF_DATE).set_index("Aging Bucket")
    assert aging.loc["0–30 Days Overdue", "Invoices"] == 2
    assert aging.loc["31–60 Days Overdue", "Invoices"] == 1
    assert aging.loc["61–90 Days Overdue", "Invoices"] == 1
    assert aging.loc["90+ Days Overdue", "Invoices"] == 1

    # Cash flow forecast strictly separates actual vs projected
    fc = compute_cash_flow_forecast(all_enr, payments=[{"payment_date": "2026-12-10", "amount": 15000}], horizon_days=90, extra_delay_assumption=5, reference_date=REF_DATE)
    assert fc["actual_collected_total"] == 15000.0
    assert fc["total_forecast_in_horizon"] > 0
    assert not fc["timeline_df"].empty

    # What-If Simulator must NEVER mutate input dict
    target = demo[0]
    orig_bal = target["outstanding_balance"]
    orig_delay = target["avg_past_delay_days"]
    sim = simulate_invoice_risk(target, simulated_payment=40000, simulated_avg_delay=1, simulated_due_shift_days=14, reference_date=REF_DATE)
    assert sim["is_read_only"] is True
    assert target["outstanding_balance"] == orig_bal
    assert target["avg_past_delay_days"] == orig_delay
    assert sim["simulated"]["score"] < sim["baseline"]["score"]

    # Heatmap & Collection Priority Engine
    hm = build_risk_heatmap_matrix(all_enr)
    assert "Composite Risk" in hm.columns and len(hm) > 5
    pq = build_explained_priority_queue(all_enr)
    assert "Why Prioritized" in pq.columns and pq.iloc[0]["Rank"] == 1

    # Business Performance Score
    perf = compute_business_performance_score(all_enr, compute_portfolio_summary(all_enr))
    assert 0 <= perf["overall_score"] <= 100
    assert len(perf["components"]) == 4


def test_data_quality_monitor_and_demo_live_migration(tmp_path: Path):
    import sqlite3

    # Create a legacy DB lacking is_demo and category/entity_id columns
    legacy_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(legacy_path))
    conn.execute("""
        CREATE TABLE invoices (
            id TEXT PRIMARY KEY, customer TEXT, amount REAL, outstanding_balance REAL,
            due_date TEXT, invoice_date TEXT, avg_past_delay_days REAL, usual_order_size REAL,
            promise_date TEXT, paid_amount REAL, actual_paid_date TEXT, source TEXT,
            notes TEXT, created_at TEXT, updated_at TEXT
        )
    """)
    conn.execute("""
        INSERT INTO invoices VALUES ('OLD-1','Party A',5000,5000,'2026-12-30','2026-12-01',1,5000,'',0,'','demo','','2026-12-01','2026-12-01')
    """)
    conn.execute("""
        CREATE TABLE activity_log (id INTEGER PRIMARY KEY AUTOINCREMENT, action TEXT, details TEXT, created_at TEXT)
    """)
    conn.commit()
    conn.close()

    # Opening FinSightDatabase MUST migrate cleanly and backfill is_demo=1
    db = FinSightDatabase(db_path=legacy_path)
    assert db.count_by_scope() == {"live": 0, "demo": 1}

    # Add a live invoice & verify strict isolation
    db.upsert_invoice({"id": "LIVE-1", "customer": "Real Corp", "amount": 50000, "outstanding_balance": 50000, "due_date": "2027-01-15", "source": "manual", "is_demo": 0})
    assert db.count_by_scope() == {"live": 1, "demo": 1}
    assert len(db.list_invoices(scope="live")) == 1
    assert len(db.list_invoices(scope="demo")) == 1

    # Audit category filter
    db.log_activity("Imported CSV", "real.csv", category="IMPORT", entity_id="LIVE-1")
    db.log_activity("Exported PDF", "exec.pdf", category="REPORT")
    assert len(db.list_activity(category="IMPORT")) == 1
    assert len(db.list_activity(category="REPORT")) == 1

    # Data quality monitor detects bad rows & inconsistencies
    bad_rows = [
        {"id": "BAD-1", "customer": "X", "amount": 1000, "outstanding_balance": 800, "paid_amount": 0, "due_date": "2026-12-01", "invoice_date": "2026-12-20"},
        {"id": "BAD-1", "customer": "X", "amount": 1000, "outstanding_balance": 1000, "paid_amount": 0, "due_date": "not-a-date", "invoice_date": ""},
    ]
    dq = run_data_quality_audit(bad_rows)
    assert dq["critical_count"] >= 2
    assert dq["warning_count"] >= 2
    assert dq["health_score"] < 70


def test_explainable_ai_permutation_importance():
    rows = []
    base = date(2025, 1, 1)
    for i in range(40):
        due = base + timedelta(days=i * 4)
        is_late = 1 if i % 2 == 0 else 0
        paid = due + timedelta(days=9 if is_late else -1)
        rows.append(
            f"XAI-{i},Cust {i % 5},{90000 if is_late else 20000},{due.isoformat()},{(due - timedelta(days=30)).isoformat()},"
            f"{paid.isoformat()},{10 if is_late else 1},{40000 if is_late else 20000}"
        )
    csv_text = "Invoice ID,Customer,Amount,Due Date,Invoice Date,Actual Paid Date,Avg Past Delay Days,Usual Order Size\n" + "\n".join(rows)
    hist = parse_historical_outcomes_csv(csv_text, filename="xai.csv")
    labeled = collect_labeled_training_data([], hist)
    bundle = train_and_evaluate_model(labeled, algorithm="Random Forest")
    assert "permutation_importances" in bundle
    assert len(bundle["permutation_importances"]) > 0


def test_customer_360_profile_edge_cases(tmp_path: Path):
    db = FinSightDatabase(db_path=tmp_path / "c360.db")

    # 1. Customer with multiple invoices, partial payment, overdue invoice, and broken promise
    db.upsert_invoice({"id": "C-1", "customer": "Apex Co", "amount": 100000, "outstanding_balance": 100000, "due_date": "2026-12-10", "invoice_date": "2026-11-10", "avg_past_delay_days": 9, "usual_order_size": 50000, "source": "manual"})
    db.upsert_invoice({"id": "C-2", "customer": "Apex Co", "amount": 50000, "outstanding_balance": 50000, "due_date": "2027-01-20", "invoice_date": "2026-12-20", "avg_past_delay_days": 6, "usual_order_size": 50000, "source": "manual"})
    db.upsert_invoice({"id": "C-3", "customer": "Apex Co", "amount": 25000, "outstanding_balance": 25000, "due_date": "2026-12-01", "invoice_date": "2026-11-01", "avg_past_delay_days": 8, "usual_order_size": 25000, "source": "manual"})
    db.record_payment("C-1", 40000, "UPI", "2026-12-20", reference="UPI-C1")
    db.record_payment("C-3", 25000, "NEFT", "2026-12-05", reference="NEFT-C3")
    db.save_promise("C-1", "2026-12-22", note="Missed promise")
    db.update_customer_profile("Apex Co", email="ap@apex.example", phone="+91-9800000001", notes="Key account")

    enr = enrich_invoices(db.list_invoices(), reference_date=REF_DATE)
    c_invs = [i for i in enr if i["customer"] == "Apex Co"]
    c_ids = {i["id"] for i in c_invs}
    c_pays = [p for p in db.list_payments() if p["invoice_id"] in c_ids]
    c_proms = [pr for pr in db.list_promises() if pr["invoice_id"] in c_ids]
    c_rec = next(c for c in db.list_customers() if c["name"] == "Apex Co")

    p = build_customer_360_profile("Apex Co", c_invs, c_pays, c_proms, c_rec, reference_date=REF_DATE)
    assert p["total_billed"] == 175000.0
    assert p["total_paid"] == 65000.0
    assert p["total_outstanding"] == 110000.0
    assert p["total_invoices"] == 3
    assert p["pending_count"] == 2
    assert p["overdue_count"] == 1
    assert p["partial_invoice_count"] == 1
    assert p["promise_summary"]["active"] == 1
    assert p["promise_summary"]["broken"] == 1
    assert set(p["receipts_df"]["Type"].tolist()) == {"Partial Payment", "Full Settlement"}
    assert not p["payment_trend_df"].empty
    assert any(ins["title"] == "Overdue Exposure" for ins in p["insights"])
    assert any(ins["title"] == "Missed Promise-to-Pay" for ins in p["insights"])

    # 2. Customer with NO payment history and missing optional fields
    db.upsert_invoice({"id": "N-1", "customer": "Quiet Co", "amount": 20000, "outstanding_balance": 20000, "due_date": "2027-01-30", "source": "manual"})
    enr2 = enrich_invoices(db.list_invoices(), reference_date=REF_DATE)
    q_invs = [i for i in enr2 if i["customer"] == "Quiet Co"]
    q_prof = build_customer_360_profile("Quiet Co", q_invs, [], [], {}, reference_date=REF_DATE)
    assert q_prof["total_paid"] == 0.0
    assert q_prof["avg_past_delay_days"] is None
    assert q_prof["receipts_df"].empty
    assert q_prof["profile"]["contact_email"] == ""
    assert any(ins["title"] == "No Payment History Recorded" for ins in q_prof["insights"])
    assert any(ins["title"] == "Missing Delay History" for ins in q_prof["insights"])

    assert p["reliability_grade"] == "D"
    assert p["credit_check"]["decision"] == "Hold"
    assert q_prof["reliability_grade"] == "A"
    assert q_prof["credit_check"]["decision"] == "Approve"
    spike_check = evaluate_repeat_order_credit(q_prof, order_amount=100000)
    # Quiet Co has no usual_order_size so relies on grade A unless usual size is set
    assert spike_check["decision"] == "Approve"


def test_xlsx_import_and_monthly_excel_export():
    import io
    from openpyxl import Workbook, load_workbook

    wb = Workbook()
    ws = wb.active
    ws.append(["Invoice ID", "Customer", "Amount", "Due Date", "Outstanding Balance"])
    ws.append(["XLSX-1", "Sage Buyer", 45000, date(2026, 12, 28), 45000])
    buf = io.BytesIO()
    wb.save(buf)

    parsed = parse_and_validate_invoices_file(buf.getvalue(), filename="invoices.xlsx")
    assert parsed["total_rows"] == 1
    assert parsed["records"][0]["id"] == "XLSX-1"
    assert parsed["records"][0]["due_date"] == "2026-12-28"

    # Missing required columns in XLSX raises structured error
    wb_bad = Workbook()
    wb_bad.active.append(["Customer", "Amount"])
    wb_bad.active.append(["Sage Buyer", 1000])
    buf_bad = io.BytesIO()
    wb_bad.save(buf_bad)
    with pytest.raises(CSVValidationError) as exc:
        parse_and_validate_invoices_file(buf_bad.getvalue(), filename="bad.xlsx")
    assert "Invoice ID" in exc.value.missing_columns

    # Monthly Excel export creates valid multi-sheet workbook
    enriched = enrich_invoices(demo_invoice_dicts(), reference_date=REF_DATE)
    xl_bytes = build_monthly_summary_excel("2026-12", enriched, [])
    xl_wb = load_workbook(io.BytesIO(xl_bytes))
    assert set(xl_wb.sheetnames) == {"Summary", "Monthly Invoices", "Monthly Payments"}


def test_on_account_fifo_payment_and_min_clear_high_risk(tmp_path: Path):
    db = FinSightDatabase(db_path=tmp_path / "fifo.db")
    db.upsert_invoice({"id": "F-1", "customer": "FIFO Co", "amount": 20000, "outstanding_balance": 20000, "due_date": "2026-12-10", "avg_past_delay_days": 9, "usual_order_size": 10000})
    db.upsert_invoice({"id": "F-2", "customer": "FIFO Co", "amount": 50000, "outstanding_balance": 50000, "due_date": "2026-12-15", "avg_past_delay_days": 9, "usual_order_size": 25000})

    with pytest.raises(ValueError, match="greater than 0"):
        db.record_on_account_fifo_payment("FIFO Co", 0, "UPI", "2026-12-26")
    with pytest.raises(ValueError, match="exceeds"):
        db.record_on_account_fifo_payment("FIFO Co", 80000, "NEFT", "2026-12-26")

    res = db.record_on_account_fifo_payment("FIFO Co", 35000, "NEFT", "2026-12-26", reference="UTR-1")
    assert res["total_applied"] == 35000.0
    assert res["remaining_customer_balance"] == 35000.0
    assert len(res["allocations"]) == 2
    assert db.get_invoice("F-1")["outstanding_balance"] == 0.0
    assert db.get_invoice("F-2")["outstanding_balance"] == 35000.0

    # F-2 downgraded to WATCH • PARTIAL PAID
    f2_scored = score_invoice(db.get_invoice("F-2"), reference_date=REF_DATE)
    assert f2_scored["risk"] == "WATCH"
    assert f2_scored["display_tag"] == "WATCH • PARTIAL PAID"

    # Minimum payment to clear High Risk on untouched HIGH risk invoice
    demo = enrich_invoices(demo_invoice_dicts(), reference_date=REF_DATE)
    high_inv = next(i for i in demo if i["risk"] == "HIGH")
    mc = compute_min_payment_to_clear_high_risk(high_inv, reference_date=REF_DATE)
    assert mc["already_cleared"] is False
    assert mc["min_payment_to_clear_high"] == 1.0
    assert "https://wa.me/?text=" in whatsapp_reminder_url("Hello Party A")


def test_feedback_persistence_and_summary_stats(tmp_path: Path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    db_file = tmp_path / "feedback_test.db"
    db = FinSightDatabase(db_path=db_file)
    db.ensure_seeded()

    # Initial 6 realistic seeded rows across modules
    init_sum = db.get_feedback_summary()
    assert init_sum["total_count"] == 6
    assert init_sum["average_rating"] == 4.3
    assert init_sum["positive_count"] == 5
    assert init_sum["positive_pct"] == 83.3
    assert [d["stars"] for d in init_sum["distribution"]] == [5, 4, 3, 2, 1]
    assert len(init_sum["recent_comments"]) == 3

    # Reject invalid ratings
    with pytest.raises(ValueError, match="between 1 and 5"):
        db.add_feedback(0, "Overall Experience", "Bad rating")
    with pytest.raises(ValueError, match="between 1 and 5"):
        db.add_feedback(6, "Overall Experience", "Too high")

    # Insert anonymous and named feedback; recompute summary stats
    anon_row = db.add_feedback(
        2,
        "Invoice Risk",
        "Filter pills are fast; would love bulk export.",
        is_anonymous=True,
        submitted_by="ShouldBeHidden",
    )
    assert anon_row["submitted_by"] == "Anonymous"

    named_row = db.add_feedback(
        5,
        "Owner Summary & Reports",
        "Friday gap simulator saves weekly cash planning time.",
        is_anonymous=False,
        submitted_by="Meera · CFO",
    )
    assert named_row["submitted_by"] == "Meera · CFO"

    updated_sum = db.get_feedback_summary()
    assert updated_sum["total_count"] == 8
    assert updated_sum["positive_count"] == 6
    assert updated_sum["positive_pct"] == 75.0
    assert updated_sum["average_rating"] == 4.1
    assert updated_sum["recent_comments"][0]["author"] == "Meera · CFO"
    assert updated_sum["recent_comments"][1]["author"] == "Anonymous"

    # Reset Demo restores exact 6 seed rows
    db.reset_to_demo()
    assert db.get_feedback_summary()["total_count"] == 6

    # Interactive UI submission on the 7th Feedback page via AppTest
    monkeypatch.setenv("FINSIGHT_DB_PATH", str(db_file))
    app_path = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    at.sidebar.radio[0].set_value("Feedback").run()
    assert not at.exception

    at.feedback(key="fb_stars").set_value(4)  # 5 out of 5 stars
    at.selectbox(key="fb_category").select("Customer 360°")
    at.text_area(key="fb_comment").set_value("Credit check decision card is very clear.")
    at.checkbox(key="fb_anonymous").uncheck().run()
    at.text_input(key="fb_submitted_by").set_value("Rohan · Credit Analyst")
    at.button(key="btn_submit_feedback").click().run()
    assert not at.exception

    reopened = FinSightDatabase(db_path=db_file)
    final_sum = reopened.get_feedback_summary()
    assert final_sum["total_count"] == 7
    assert final_sum["recent_comments"][0]["author"] == "Rohan · Credit Analyst"
    assert final_sum["recent_comments"][0]["category"] == "Customer 360°"
