"""FinSight RiskTag — 6-Screen B2B Receivables Risk & Cash-Flow Intelligence App."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from finsight.config import (
    APP_NAME,
    APP_TAGLINE,
    APP_VERSION,
    PAYMENT_MODES,
    format_date_display,
    format_inr,
)
from finsight.csv_utils import (
    CSVValidationError,
    build_monthly_summary_excel,
    export_invoices_csv_bytes,
    generate_historical_template_csv_bytes,
    generate_sample_csv_bytes,
    parse_and_validate_invoices_file,
    parse_historical_outcomes_file,
)
from finsight.database import (
    FinSightDatabase,
    get_configured_database_url,
    get_db_path,
)
from finsight.intelligence import (
    build_customer_360_profile,
    build_explained_priority_queue,
    evaluate_repeat_order_credit,
    simulate_invoice_risk,
)
from finsight.ml_analytics import (
    check_ml_eligibility,
    collect_labeled_training_data,
    compute_customer_analytics,
    compute_monthly_trends,
    compute_portfolio_summary,
    predict_open_invoices,
    train_and_evaluate_model,
)
from finsight.pdf_reports import (
    build_business_risk_pdf,
    build_customer_risk_pdf,
    build_invoice_risk_pdf,
    build_monthly_summary_pdf,
)
from finsight.risk_engine import (
    RISK_PRIORITY,
    enrich_invoices,
    generate_reminder_message,
    score_invoice,
    whatsapp_reminder_url,
)
from finsight.ui_theme import (
    PALETTE,
    build_css,
    esc,
    render_badge_html,
    render_kpi_grid_html,
    style_plotly,
)

st.set_page_config(
    page_title=f"{APP_NAME} — {APP_TAGLINE}",
    page_icon=":material/shield:",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_PAGES = [
    "Overview & Import",
    "Invoice Risk",
    "What-If Simulator",
    "Customer 360°",
    "Payment & Promise Tracker",
    "Owner Summary & Reports",
    "Feedback",
]

FEEDBACK_CATEGORIES = [
    "Overview & Import",
    "Invoice Risk",
    "What-If Simulator",
    "Customer 360°",
    "Payment & Promise Tracker",
    "Owner Summary & Reports",
    "Overall Experience",
]


@st.cache_resource
def _get_database_cached(db_key: str) -> FinSightDatabase:
    db = FinSightDatabase()
    db.ensure_seeded()
    return db


def get_database() -> FinSightDatabase:
    db_mod_path = Path(__file__).resolve().parent / "finsight" / "database.py"
    try:
        mod_mtime = db_mod_path.stat().st_mtime_ns
    except OSError:
        mod_mtime = 0
    db_key = f"{get_db_path()}|{get_configured_database_url() or ''}|{mod_mtime}"
    db = _get_database_cached(db_key)
    if (
        not hasattr(db, "record_on_account_fifo_payment")
        or not hasattr(db, "count_by_scope")
        or not hasattr(db, "get_feedback_summary")
    ):
        import importlib
        import finsight.database as db_mod

        importlib.reload(db_mod)
        _get_database_cached.clear()
        db = db_mod.FinSightDatabase()
        db.ensure_seeded()
    return db


def load_app_state(db: FinSightDatabase) -> dict[str, Any]:
    settings = db.get_settings()
    high_thr = int(float(settings.get("high_risk_threshold", "55")))
    watch_thr = int(float(settings.get("watch_risk_threshold", "20")))
    currency = settings.get("currency_symbol", "₹")
    company = settings.get("company_name", APP_NAME)
    friday_target = float(settings.get("friday_supplier_target", "350000") or 350000)

    raw_invoices = db.list_invoices(scope="all")
    enriched = enrich_invoices(
        raw_invoices,
        reference_date=date.today(),
        high_threshold=high_thr,
        watch_threshold=watch_thr,
    )
    payments = db.list_payments()
    promises = db.list_promises()
    activity = db.list_activity(limit=80)
    summary = compute_portfolio_summary(enriched)

    return {
        "settings": settings,
        "high_threshold": high_thr,
        "watch_threshold": watch_thr,
        "currency": currency,
        "company_name": company,
        "friday_supplier_target": friday_target,
        "raw_invoices": raw_invoices,
        "invoices": enriched,
        "payments": payments,
        "promises": promises,
        "activity": activity,
        "summary": summary,
    }


def _go_to(page: str, invoice_id: str | None = None) -> None:
    st.session_state["nav_page"] = page
    st.session_state["_sync_nav_to_radio"] = True
    if invoice_id:
        st.session_state["selected_invoice_id"] = invoice_id


def _render_page_header(title: str, subtitle: str, badge_text: str | None = None) -> None:
    pill_html = f'<span class="fs-pill">{esc(badge_text)}</span>' if badge_text else ""
    st.markdown(
        f"""
        <div class="fs-page-header">
            <div>
                <h1 class="fs-page-title">{esc(title)}</h1>
                <p class="fs-page-subtitle">{esc(subtitle)}</p>
            </div>
            <div>{pill_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _invoice_df(items: list[dict[str, Any]], ml_preds: dict[str, dict[str, Any]] | None = None) -> pd.DataFrame:
    if not items:
        return pd.DataFrame()
    rows = []
    for i in items:
        row: dict[str, Any] = {
            "Invoice ID": i["id"],
            "Customer": i["customer"],
            "Amount": i["amount"],
            "Outstanding": i["outstanding_balance"],
            "Due Date": i["due_date"],
            "Due Status": i["due_status"],
            "Risk Tag": i.get("display_tag") or i["risk"],
            "Score": int(i["score"]),
            "Promise Date": i["promise_date"] or "—",
        }
        if ml_preds is not None:
            pred = ml_preds.get(i["id"])
            row["Delay Risk %"] = pred["ML Late Probability %"] if pred else None
        rows.append(row)
    return pd.DataFrame(rows)


def _ml_pred_lookup(bundle: dict[str, Any] | None, invoices: list[dict[str, Any]]) -> dict[str, dict[str, Any]] | None:
    if not bundle:
        return None
    preds_df = predict_open_invoices(bundle, invoices)
    if preds_df.empty:
        return {}
    return {str(row["Invoice ID"]): dict(row) for _, row in preds_df.iterrows()}


# ---------------- Screen 1: Overview & Import ----------------

def page_overview_import(db: FinSightDatabase, state: dict[str, Any]) -> None:
    s = state["summary"]
    cur = state["currency"]
    invoices = state["invoices"]

    _render_page_header(
        "Overview & Import",
        "Monitor open receivables exposure, upload live CSV/Excel invoices, and review priority accounts.",
        f"{s['total_invoices']} invoices · {s['open_invoices']} open",
    )

    watch_total = sum(float(i["outstanding_balance"]) for i in invoices if i["risk"] == "WATCH")
    st.markdown(
        render_kpi_grid_html([
            ("Total Open Receivables", format_inr(s["total_outstanding"], cur), f"{s['open_invoices']} open · {s['settled_invoices']} settled", "c-sage"),
            ("High-Risk Exposure", format_inr(s["high_risk_exposure"], cur), f"{s['high_count']} high-risk invoice(s)", "c-red"),
            ("Watch Exposure", format_inr(watch_total, cur), f"{s['watch_count']} watch invoice(s)", "c-amber"),
            ("Expected Collection", format_inr(s["expected_collection"], cur), f"Includes {format_inr(s['total_received'], cur)} received", "c-green"),
        ]),
        unsafe_allow_html=True,
    )

    if st.session_state.get("import_flash"):
        st.success(st.session_state.pop("import_flash"), icon=":material/check_circle:")

    with st.container(border=True):
        st.subheader("Import Receivables (CSV / Excel)", icon=":material/upload_file:")
        st.caption("Upload a .csv or .xlsx ledger with the expected column structure below:")
        st.code("Invoice ID | Customer | Amount | Due Date | Outstanding Balance", language=None)

        nonce = int(st.session_state.get("uploader_nonce", 0))
        uploaded = st.file_uploader(
            "Upload CSV or XLSX invoice file",
            type=["csv", "xlsx"],
            key=f"overview_file_uploader_{nonce}",
            label_visibility="collapsed",
        )

        b1, b2, b3 = st.columns(3)
        b1.download_button(
            "Download Sample CSV",
            data=generate_sample_csv_bytes(),
            file_name="finsight-sample-invoices.csv",
            mime="text/csv",
            width="stretch",
            icon=":material/download:",
        )
        sim_clicked = b2.button("Simulate Invalid CSV", width="stretch", icon=":material/bug_report:", key="btn_simulate_invalid_csv")
        b3.download_button(
            "Export Active CSV",
            data=export_invoices_csv_bytes(invoices),
            file_name=f"finsight-receivables-{date.today().isoformat()}.csv",
            mime="text/csv",
            width="stretch",
            disabled=not invoices,
            icon=":material/table_view:",
        )

        parsed_result: dict[str, Any] | None = None
        if sim_clicked:
            try:
                parse_and_validate_invoices_file(
                    b"Customer,Amount\nParty A,5000\n",
                    filename="invalid_sample.csv",
                    existing_ids_lower=db.invoice_ids_lower(),
                )
            except CSVValidationError as exc:
                st.session_state["import_error"] = {
                    "message": str(exc),
                    "missing_columns": exc.missing_columns,
                    "row_errors": exc.row_errors,
                }
        elif uploaded is not None:
            try:
                parsed_result = parse_and_validate_invoices_file(
                    uploaded.getvalue(),
                    filename=uploaded.name,
                    existing_ids_lower=db.invoice_ids_lower(),
                )
                st.session_state.pop("import_error", None)
            except CSVValidationError as exc:
                st.session_state["import_error"] = {
                    "message": str(exc),
                    "missing_columns": exc.missing_columns,
                    "row_errors": exc.row_errors,
                }

        err_state = st.session_state.get("import_error")
        if err_state:
            lines = [err_state["message"]]
            if err_state.get("missing_columns"):
                lines.append("Missing required columns: " + ", ".join(err_state["missing_columns"]))
            for row_err in err_state.get("row_errors", []):
                lines.append(f"• {row_err}")
            st.error("\n\n".join(lines), icon=":material/error:")
            if st.button("Retry / Clear Error", type="primary", icon=":material/refresh:", key="btn_retry_clear_error"):
                st.session_state.pop("import_error", None)
                st.session_state["uploader_nonce"] = nonce + 1
                st.rerun()
        elif parsed_result is not None:
            st.success(f"Validated {parsed_result['total_rows']} invoice row(s) from {uploaded.name}.", icon=":material/check:")
            if parsed_result["duplicate_in_db"]:
                st.warning(f"Duplicate Invoice IDs already in database: {', '.join(parsed_result['duplicate_in_db'][:8])}")
            for w in parsed_result.get("warnings", [])[:5]:
                st.caption(w)

            preview_df = pd.DataFrame(parsed_result["records"])[["id", "customer", "amount", "outstanding_balance", "due_date"]]
            preview_df.columns = ["Invoice ID", "Customer", "Amount", "Outstanding Balance", "Due Date"]
            st.dataframe(
                preview_df.head(15),
                hide_index=True,
                alt="Preview of validated rows ready to import",
                column_config={
                    "Amount": st.column_config.NumberColumn(format=f"{cur}%.0f"),
                    "Outstanding Balance": st.column_config.NumberColumn(format=f"{cur}%.0f"),
                },
            )
            c_mode, c_btn = st.columns([2, 1], vertical_alignment="bottom")
            import_mode = c_mode.segmented_control(
                "Duplicate handling",
                ["Skip duplicates", "Update existing", "Replace all"],
                default="Skip duplicates",
                required=True,
                key="overview_import_mode",
            )
            if c_btn.button("Confirm Import", type="primary", width="stretch", key="btn_confirm_import"):
                mode_key = "replace" if import_mode == "Replace all" else ("update" if import_mode == "Update existing" else "skip")
                for rec in parsed_result["records"]:
                    rec["is_demo"] = 0
                stats = db.bulk_upsert_invoices(
                    parsed_result["records"],
                    mode=mode_key,
                    log_action=f"Imported {uploaded.name}",
                )
                db.log_activity(
                    f"Imported {uploaded.name}",
                    f"Inserted {stats['inserted']}, updated {stats['updated']}, skipped {stats['skipped']}.",
                    category="IMPORT",
                )
                st.session_state["uploader_nonce"] = nonce + 1
                st.session_state["import_flash"] = (
                    f"Imported {uploaded.name}: {stats['inserted']} inserted, {stats['updated']} updated, {stats['skipped']} skipped."
                )
                st.rerun()

    st.subheader("Priority Invoices Snapshot", icon=":material/priority_high:")
    if not invoices:
        st.info("No invoices found. Upload a CSV/XLSX file above or click Reset Demo in the sidebar.")
        return

    priority = sorted(invoices, key=lambda i: (RISK_PRIORITY.get(i["risk"], 9), -i["score"], -i["outstanding_balance"]))[:10]
    ml_lookup = _ml_pred_lookup(st.session_state.get("trained_ml_bundle"), invoices)
    snap_df = _invoice_df(priority, ml_lookup)
    cols_to_show = ["Invoice ID", "Customer", "Outstanding", "Due Date", "Due Status", "Risk Tag", "Score"]
    if "Delay Risk %" in snap_df.columns:
        cols_to_show.append("Delay Risk %")
    st.dataframe(
        snap_df[cols_to_show],
        hide_index=True,
        alt="Priority invoices ranked by risk tier and open balance",
        column_config={
            "Outstanding": st.column_config.NumberColumn(format=f"{cur}%.0f"),
            "Score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d/100"),
            "Delay Risk %": st.column_config.NumberColumn(format="%.1f%%"),
        },
    )


# ---------------- Screen 2: Invoice Risk ----------------

def page_invoice_risk(db: FinSightDatabase, state: dict[str, Any]) -> None:
    invoices = state["invoices"]
    cur = state["currency"]

    _render_page_header(
        "Invoice Risk",
        "Filter scored invoices, inspect plain-English risk drivers, send pre-due check-ins, and review ML diagnostics.",
        f"{state['summary']['high_count']} high risk · {state['summary']['watch_count']} watch",
    )

    if not invoices:
        st.info("No invoices available. Import data on Overview & Import or reset demo.")
        return

    c_pill, c_search, c_sort = st.columns([1.45, 1.35, 0.9], vertical_alignment="center")
    with c_pill:
        risk_pill = st.pills(
            "Risk Filter",
            ["All", "High Risk", "Watch", "On-Track"],
            default="All",
            required=True,
            selection_mode="single",
            label_visibility="collapsed",
            key="inv_risk_filter_pill",
        )
    with c_search:
        search_q = st.text_input(
            "Search invoices",
            placeholder="Search Invoice ID or customer...",
            label_visibility="collapsed",
            key="inv_risk_search",
        )
    with c_sort:
        sort_by = st.selectbox(
            "Sort invoices",
            ["Risk Priority", "Collection Priority", "Due Date Soonest", "Highest Balance"],
            label_visibility="collapsed",
            key="inv_risk_sort",
        )

    def _matches_pill(inv: dict[str, Any]) -> bool:
        if risk_pill == "High Risk":
            return inv["risk"] == "HIGH"
        if risk_pill == "Watch":
            return inv["risk"] == "WATCH"
        if risk_pill == "On-Track":
            return inv["risk"] == "ON-TRACK"
        return True

    q = search_q.strip().lower()
    filtered = [i for i in invoices if _matches_pill(i) and (not q or q in i["id"].lower() or q in i["customer"].lower())]

    if sort_by == "Due Date Soonest":
        filtered.sort(key=lambda x: x["due_date"])
    elif sort_by == "Highest Balance":
        filtered.sort(key=lambda x: -x["outstanding_balance"])
    elif sort_by == "Collection Priority":
        filtered.sort(key=lambda x: -x["collection_priority"])
    else:
        filtered.sort(key=lambda x: (RISK_PRIORITY.get(x["risk"], 9), -x["score"], -x["outstanding_balance"]))

    ml_bundle = st.session_state.get("trained_ml_bundle")
    ml_lookup = _ml_pred_lookup(ml_bundle, invoices)

    if not filtered:
        st.warning("No invoices match the selected risk pill and search query.")
    else:
        st.dataframe(
            _invoice_df(filtered, ml_lookup),
            hide_index=True,
            alt="Filtered invoices with risk scores, due status, and promise dates",
            column_config={
                "Amount": st.column_config.NumberColumn(format=f"{cur}%.0f"),
                "Outstanding": st.column_config.NumberColumn(format=f"{cur}%.0f"),
                "Score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d/100"),
                "Delay Risk %": st.column_config.NumberColumn(format="%.1f%%"),
            },
        )

        id_options = [i["id"] for i in filtered]
        default_id = st.session_state.get("selected_invoice_id", id_options[0])
        if default_id not in id_options:
            default_id = id_options[0]
        chosen_id = st.selectbox(
            "Select Invoice for Details",
            id_options,
            index=id_options.index(default_id),
            format_func=lambda iid: next(
                f"{x['id']} · {x['customer']} · {format_inr(x['outstanding_balance'], cur)} ({x.get('display_tag') or x['risk']})"
                for x in filtered if x["id"] == iid
            ),
            key="inv_risk_selected",
        )
        st.session_state["selected_invoice_id"] = chosen_id
        inv = next(i for i in filtered if i["id"] == chosen_id)
        ml_info = ml_lookup.get(inv["id"]) if ml_lookup else None

        left, right = st.columns([1.1, 1.0])
        with left:
            with st.container(border=True):
                st.markdown(
                    f"""
                    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.65rem;">
                        <h3 style="margin:0;">{esc(inv['id'])} — {esc(inv['customer'])}</h3>
                        {render_badge_html(inv['risk'], partial_paid=inv['partial_paid'])}
                    </div>
                    <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:0.55rem;font-size:0.84rem;margin-bottom:0.65rem;">
                        <div><span style="color:{PALETTE['text_dim']};font-size:0.72rem;">RISK SCORE</span><br><b>{inv['score']} / 100</b></div>
                        <div><span style="color:{PALETTE['text_dim']};font-size:0.72rem;">OUTSTANDING</span><br><b>{esc(format_inr(inv['outstanding_balance'], cur))}</b></div>
                        <div><span style="color:{PALETTE['text_dim']};font-size:0.72rem;">DUE DATE</span><br><b>{esc(format_date_display(inv['due_date']))}</b></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown("**Risk Reasons & Signals**")
                for reason in inv["reasons"]:
                    st.markdown(f"- {reason}")
                if ml_info:
                    st.info(
                        f"**Trained ML Prediction ({ml_bundle['algorithm']}):** "
                        f"{ml_info['ML Late Probability %']:.1f}% late risk ({ml_info['ML Predicted Class']}) — "
                        f"{ml_info['Primary ML Driver']}",
                        icon=":material/psychology:",
                    )
                else:
                    st.caption(f"Suggested next step: {inv['action']}")

                factor_rows = [f for f in inv.get("factors", []) if f.get("max_points", 0) > 0]
                if factor_rows:
                    bar_colors = [
                        PALETTE["red"] if f["points"] >= 25 else (PALETTE["amber"] if f["points"] > 0 else PALETTE["green"])
                        for f in factor_rows
                    ]
                    fig_f = go.Figure()
                    fig_f.add_trace(
                        go.Bar(
                            y=[f["factor"] for f in factor_rows],
                            x=[f["max_points"] for f in factor_rows],
                            orientation="h",
                            name="Max Points",
                            marker_color="rgba(148, 163, 184, 0.22)",
                        )
                    )
                    fig_f.add_trace(
                        go.Bar(
                            y=[f["factor"] for f in factor_rows],
                            x=[f["points"] for f in factor_rows],
                            orientation="h",
                            name="Assigned Points",
                            marker_color=bar_colors,
                        )
                    )
                    fig_f.update_layout(barmode="overlay", yaxis=dict(autorange="reversed"), showlegend=False)
                    style_plotly(fig_f, height=195, title="Factor Contribution Breakdown")
                    st.plotly_chart(
                        fig_f,
                        width="stretch",
                        alt=f"Factor contribution breakdown for {inv['id']} showing points per risk driver",
                    )

        with right:
            with st.container(border=True):
                st.markdown("**Polite Pre-Due Check-In Message**")
                default_tone = "overdue" if inv.get("is_overdue") else ("promise" if inv.get("promise_date") else "polite")
                tone = st.segmented_control(
                    "Reminder tone",
                    ["polite", "overdue", "promise"],
                    default=default_tone,
                    required=True,
                    format_func=lambda t: {"polite": "Polite Pre-Due", "overdue": "Overdue", "promise": "Promise Follow-Up"}[t],
                    key=f"inv_msg_tone_{inv['id']}",
                )
                msg = generate_reminder_message(inv, tone=tone or "polite")
                st.code(msg, language=None)
                c_wa, c_pay = st.columns(2)
                c_wa.link_button(
                    "WhatsApp Web",
                    whatsapp_reminder_url(msg),
                    icon=":material/chat:",
                    width="stretch",
                )
                if c_pay.button(
                    "Open in Payment Tracker",
                    type="primary",
                    icon=":material/payments:",
                    width="stretch",
                    key="btn_jump_payment_tracker",
                ):
                    _go_to("Payment & Promise Tracker", invoice_id=inv["id"])
                    st.rerun()

    st.space("small")
    with st.expander("Technical ML Validation (Model Health)", expanded=False):
        hist_rows = db.list_historical_outcomes()
        labeled_df = collect_labeled_training_data(state["raw_invoices"], hist_rows)
        elig = check_ml_eligibility(labeled_df)

        st.markdown(
            render_kpi_grid_html([
                ("Labeled Settled Rows", str(elig["n_samples"]), "Genuine settled outcomes", "c-sage"),
                ("On-Time Class (0)", str(elig["class_counts"][0]), "Paid on or before due date", "c-green"),
                ("Late Class (1)", str(elig["class_counts"][1]), "Paid after due date", "c-red"),
                ("Model Eligibility", "Ready" if elig["eligible"] else "Needs Data", "Min 20 rows (5+ per class)", "c-green" if elig["eligible"] else "c-amber"),
            ]),
            unsafe_allow_html=True,
        )

        u1, u2 = st.columns([2.0, 1.0], vertical_alignment="bottom")
        hist_file = u1.file_uploader(
            "Upload historical settled invoices (.csv or .xlsx) with Actual Paid Date, Payment Delay Days, or Is Late",
            type=["csv", "xlsx"],
            key="inv_ml_hist_upload",
        )
        u2.download_button(
            "Download Template CSV",
            data=generate_historical_template_csv_bytes(),
            file_name="finsight-historical-template.csv",
            mime="text/csv",
            width="stretch",
        )
        if hist_rows and u2.button("Clear Historical Data", width="stretch", key="btn_clear_hist_ml"):
            db.clear_historical_outcomes()
            st.session_state.pop("trained_ml_bundle", None)
            st.rerun()

        if hist_file is not None:
            try:
                parsed_hist = parse_historical_outcomes_file(hist_file.getvalue(), filename=hist_file.name)
                if st.button(f"Save {len(parsed_hist)} Historical Record(s)", type="primary", key="btn_save_hist_ml"):
                    db.save_historical_outcomes(parsed_hist, dataset_name=hist_file.name)
                    st.success(f"Saved {len(parsed_hist)} historical record(s).")
                    st.rerun()
            except CSVValidationError as exc:
                st.error(str(exc), icon=":material/error:")

        if not elig["eligible"]:
            st.warning(elig["reason"], icon=":material/info:")
        else:
            mc1, mc2, mc3 = st.columns([1.4, 1.0, 1.0], vertical_alignment="bottom")
            algo = mc1.selectbox("Algorithm", ["Random Forest", "Logistic Regression", "Decision Tree"], key="ml_algo_select")
            test_pct = mc2.slider("Holdout Test %", min_value=20, max_value=40, value=25, step=5, key="ml_holdout_pct")
            if mc3.button("Train & Evaluate", type="primary", width="stretch", key="btn_train_ml"):
                bundle = train_and_evaluate_model(labeled_df, algorithm=algo, test_size=test_pct / 100.0)
                st.session_state["trained_ml_bundle"] = bundle
                db.log_activity(
                    "Trained ML model",
                    f"{algo} (Accuracy {bundle['metrics']['accuracy']*100:.1f}%, F1 {bundle['metrics']['f1']*100:.1f}%).",
                    category="ML",
                )

            bundle = st.session_state.get("trained_ml_bundle")
            if bundle:
                met = bundle["metrics"]
                st.markdown(
                    render_kpi_grid_html([
                        ("Holdout Accuracy", f"{met['accuracy']*100:.1f}%", f"Test n={bundle['n_test']}", "c-sage"),
                        ("Precision (Late)", f"{met['precision']*100:.1f}%", f"{bundle['algorithm']}", "c-green"),
                        ("Recall (Late)", f"{met['recall']*100:.1f}%", "True late capture rate", "c-amber"),
                        ("F1 / ROC AUC", f"{met['f1']*100:.1f}%", f"AUC: {met['roc_auc']:.3f}" if met["roc_auc"] is not None else "AUC: N/A", "c-sage"),
                    ]),
                    unsafe_allow_html=True,
                )
                g1, g2 = st.columns(2)
                with g1:
                    perm_items = bundle.get("permutation_importances") or []
                    if perm_items:
                        perm_df = pd.DataFrame(perm_items)
                        fig_perm = px.bar(
                            perm_df,
                            x="mean_drop",
                            y="label",
                            orientation="h",
                            color_discrete_sequence=[PALETTE["primary"]],
                            labels={"mean_drop": "F1 Drop When Shuffled", "label": "Feature"},
                        )
                        fig_perm.update_layout(yaxis=dict(autorange="reversed"))
                        style_plotly(fig_perm, height=250, title="Holdout Permutation Feature Importance")
                        st.plotly_chart(
                            fig_perm,
                            width="stretch",
                            alt="Holdout permutation feature importance ranking predictors by F1 drop",
                        )
                with g2:
                    cm = bundle["confusion_matrix"]
                    fig_cm = go.Figure(
                        data=go.Heatmap(
                            z=cm,
                            x=["Pred On-Time", "Pred Late"],
                            y=["Actual On-Time", "Actual Late"],
                            text=cm,
                            texttemplate="%{text}",
                            colorscale=[[0.0, "#111B2E"], [1.0, PALETTE["primary"]]],
                            showscale=False,
                        )
                    )
                    style_plotly(fig_cm, height=250, title="Holdout Confusion Matrix")
                    st.plotly_chart(
                        fig_cm,
                        width="stretch",
                        alt="Holdout confusion matrix comparing actual vs predicted payment timeliness",
                    )


# ---------------- Screen 3: What-If Simulator ----------------

def page_what_if_simulator(_db: FinSightDatabase, state: dict[str, Any]) -> None:
    invoices = state["invoices"]
    cur = state["currency"]
    open_invs = [i for i in invoices if float(i["outstanding_balance"]) > 0]

    _render_page_header(
        "What-If Simulator",
        "Simulate partial payments and timing changes to preview risk tier transitions and minimum clearance amounts.",
        "READ-ONLY SANDBOX",
    )

    if not open_invs:
        st.info("All invoices are currently settled — there are no open balances to simulate.")
        return

    open_ids = [i["id"] for i in open_invs]
    default_id = st.session_state.get("selected_invoice_id", open_ids[0])
    if default_id not in open_ids:
        default_id = open_ids[0]

    chosen_id = st.selectbox(
        "Select Open Invoice",
        open_ids,
        index=open_ids.index(default_id),
        format_func=lambda iid: next(
            f"{x['id']} · {x['customer']} · {format_inr(x['outstanding_balance'], cur)} ({x.get('display_tag') or x['risk']})"
            for x in open_invs if x["id"] == iid
        ),
        key="sim_invoice_select",
    )
    inv = next(i for i in open_invs if i["id"] == chosen_id)
    st.session_state["selected_invoice_id"] = chosen_id
    max_bal = float(inv["outstanding_balance"])

    s1, s2 = st.columns([1.0, 1.35])
    with s1:
        with st.container(border=True):
            st.markdown("**Simulation Levers**")
            step_val = 100.0 if max_bal >= 100 else 1.0
            sim_pay = st.slider(
                f"Partial Payment Amount ({cur})",
                min_value=0.0,
                max_value=max_bal,
                value=0.0,
                step=step_val,
                key=f"sim_pay_{inv['id']}",
            )
            sim_due_shift = st.slider(
                "Payment Timing / Due-Date Shift (days)",
                min_value=-30,
                max_value=45,
                value=0,
                step=1,
                key=f"sim_due_{inv['id']}",
            )
            base_delay = float(inv.get("avg_past_delay_days") or 0.0)
            sim_delay = st.slider(
                "Simulated Avg Past Delay (days)",
                min_value=0.0,
                max_value=30.0,
                value=min(30.0, base_delay),
                step=1.0,
                key=f"sim_delay_{inv['id']}",
            )
            use_promise = st.checkbox("Simulate Promise-to-Pay date?", key=f"sim_prom_chk_{inv['id']}")
            sim_promise = (
                st.date_input("Simulated Promise Date", value=date.today(), key=f"sim_prom_dt_{inv['id']}").isoformat()
                if use_promise
                else ""
            )

    sim = simulate_invoice_risk(
        inv,
        simulated_payment=sim_pay,
        simulated_due_shift_days=sim_due_shift,
        simulated_avg_delay=sim_delay,
        simulated_promise_date=sim_promise,
        high_threshold=state["high_threshold"],
        watch_threshold=state["watch_threshold"],
        ml_bundle=st.session_state.get("trained_ml_bundle"),
    )
    b, sim_r = sim["baseline"], sim["simulated"]
    min_c = sim["min_clear_high_risk"]

    ml_val = (
        f"{sim['simulated_ml_prob']:.1f}%"
        if sim["simulated_ml_prob"] is not None
        else f"{sim_r['score']}%"
    )
    ml_foot = (
        f"Baseline ML: {sim['baseline_ml_prob']:.1f}%"
        if sim["baseline_ml_prob"] is not None
        else "Heuristic likelihood (train ML in Invoice Risk)"
    )

    if min_c["already_cleared"]:
        min_val = format_inr(0, cur)
        min_foot = f"Already {b['display_tag']} · Settle: {format_inr(max_bal, cur)}"
    else:
        min_val = format_inr(min_c["min_payment_to_clear_high"], cur)
        min_foot = f"HIGH → WATCH · Full settle: {format_inr(min_c['full_settlement_amount'], cur)}"

    with s2:
        delta_sign = "+" if sim["score_delta"] > 0 else ""
        st.markdown(
            render_kpi_grid_html([
                ("Baseline Tier", b["display_tag"], f"Score {b['score']}/100 · {format_inr(b['balance'], cur)}", "c-red" if b["risk"] == "HIGH" else ("c-amber" if b["risk"] == "WATCH" else "c-green")),
                ("Simulated Tier", sim_r["display_tag"], f"Score {sim_r['score']}/100 ({delta_sign}{sim['score_delta']} pts)", "c-green" if sim_r["risk"] in ("ON-TRACK", "SETTLED") else ("c-amber" if sim_r["risk"] == "WATCH" else "c-red")),
                ("Projected Risk Prob", ml_val, ml_foot, "c-sage"),
                ("Min ₹ to Clear High", min_val, min_foot, "c-sage"),
            ]),
            unsafe_allow_html=True,
        )

        if sim["tier_changed"] or (b["risk"] != sim_r["risk"]):
            st.success(f"Tier Transition: **{b['display_tag']} → {sim_r['display_tag']}** (Remaining: {format_inr(sim_r['balance'], cur)})", icon=":material/swap_horiz:")
        else:
            st.info(f"Tier remains **{sim_r['display_tag']}** (Remaining balance: {format_inr(sim_r['balance'], cur)})", icon=":material/info:")

        b_fac = {f["factor"]: f["points"] for f in b["factors"] if f.get("max_points", 0) > 0}
        s_fac = {f["factor"]: f["points"] for f in sim_r["factors"] if f.get("max_points", 0) > 0}
        factors = list(b_fac.keys())
        fig_cmp = go.Figure()
        fig_cmp.add_trace(go.Bar(name="Baseline", x=factors, y=[b_fac[k] for k in factors], marker_color="#64748B"))
        fig_cmp.add_trace(go.Bar(name="Simulated", x=factors, y=[s_fac.get(k, 0) for k in factors], marker_color=PALETTE["primary"]))
        fig_cmp.update_layout(barmode="group")
        style_plotly(fig_cmp, height=255, title="Baseline vs Simulated Factor Contribution")
        st.plotly_chart(
            fig_cmp,
            width="stretch",
            alt=f"Comparison of baseline versus simulated risk factor points for {inv['id']}",
        )


# ---------------- Screen 4: Customer 360° ----------------

def page_customer_360(db: FinSightDatabase, state: dict[str, Any]) -> None:
    invoices = state["invoices"]
    cur = state["currency"]

    _render_page_header(
        "Customer 360°",
        "Inspect buyer reliability grade (A–D), exposure, overdue balance, payment ledger, and repeat-order credit check.",
        f"{len({i['customer'] for i in invoices})} buyers",
    )

    if not invoices:
        st.info("No buyers available yet.")
        return

    cust_df = compute_customer_analytics(invoices)
    selected_cust = st.selectbox(
        "Select Buyer",
        cust_df["Customer"].tolist(),
        format_func=lambda name: (
            f"{name} · {cust_df.loc[cust_df['Customer'] == name, 'Risk Tier'].iloc[0]} "
            f"({format_inr(cust_df.loc[cust_df['Customer'] == name, 'Outstanding Balance'].iloc[0], cur)} open)"
        ),
        key="c360_buyer_select",
    )

    profiles = {p["name"]: p for p in db.list_customers()}
    c_invs = [i for i in invoices if i["customer"] == selected_cust]
    c_ids = {i["id"] for i in c_invs}
    c_pays = [p for p in state["payments"] if p["invoice_id"] in c_ids]
    c_proms = [pr for pr in state["promises"] if pr["invoice_id"] in c_ids]

    c360 = build_customer_360_profile(
        selected_cust,
        c_invs,
        c_pays,
        c_proms,
        profiles.get(selected_cust),
        reference_date=date.today(),
    )

    grade_color = {"A": "c-green", "B": "c-sage", "C": "c-amber", "D": "c-red"}.get(c360["reliability_grade"], "c-sage")
    st.markdown(
        render_kpi_grid_html([
            ("Reliability Grade", c360["reliability_label"], f"Avg risk score: {c360['avg_risk_score']:.0f}/100", grade_color),
            ("Total Open Exposure", format_inr(c360["total_outstanding"], cur), f"{c360['pending_count']} open · {c360['partial_invoice_count']} partial", "c-sage"),
            ("Overdue Balance", format_inr(c360["overdue_amount"], cur), f"{c360['overdue_count']} overdue ({c360['overdue_share_pct']:.1f}%)", "c-red" if c360["overdue_count"] else "c-green"),
            ("Collection Rate", f"{c360['collection_rate_pct']:.1f}%", f"{format_inr(c360['total_paid'], cur)} / {format_inr(c360['total_billed'], cur)}", "c-green"),
        ]),
        unsafe_allow_html=True,
    )

    # Compact Repeat-Order Credit Check Card
    with st.container(border=True):
        cc1, cc2, cc3 = st.columns([1.25, 0.9, 1.55], vertical_alignment="center")
        with cc1:
            typical_txt = format_inr(c360["typical_order_size"], cur) if c360["typical_order_size"] else "N/A"
            delay_txt = f"{c360['avg_past_delay_days']:.1f}d" if c360["avg_past_delay_days"] is not None else "N/A"
            st.markdown("**Repeat-Order Credit Check**")
            st.caption(f"Usual order: {typical_txt} · Avg past delay: {delay_txt}")
        with cc2:
            default_order = float(c360["typical_order_size"] or 25000.0)
            proposed_amt = st.number_input(
                f"Proposed Order ({cur})",
                min_value=0.0,
                value=default_order,
                step=1000.0,
                key=f"c360_order_amt_{selected_cust}",
            )
        credit = evaluate_repeat_order_credit(c360, order_amount=proposed_amt)
        with cc3:
            if credit["decision"] == "Hold":
                st.error(f"**Decision: Hold** — {credit['reason']}", icon=":material/block:")
            elif credit["decision"] == "Approve with Advance":
                st.warning(f"**Decision: Approve with Advance** — {credit['reason']}", icon=":material/warning:")
            else:
                st.success(f"**Decision: Approve** — {credit['reason']}", icon=":material/check_circle:")

    t_inv, t_pay, t_prom = st.tabs([
        f"Invoice Ledger ({c360['total_invoices']})",
        f"Payment Ledger ({len(c360['receipts_df'])})",
        f"Promises & Contact ({c360['promise_summary']['total']})",
    ])

    with t_inv:
        st.dataframe(
            _invoice_df(c_invs),
            hide_index=True,
            alt=f"Invoice ledger for {selected_cust}",
            column_config={
                "Amount": st.column_config.NumberColumn(format=f"{cur}%.0f"),
                "Outstanding": st.column_config.NumberColumn(format=f"{cur}%.0f"),
                "Score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d/100"),
            },
        )

    with t_pay:
        if c360["receipts_df"].empty:
            st.info("No payment receipts have been logged for this buyer yet.")
        else:
            st.dataframe(
                c360["receipts_df"],
                hide_index=True,
                alt=f"Payment receipts ledger for {selected_cust}",
                column_config={"Amount": st.column_config.NumberColumn(format=f"{cur}%.0f")},
            )

    with t_prom:
        p1, p2 = st.columns(2)
        with p1:
            if c_proms:
                st.dataframe(
                    pd.DataFrame(c_proms)[["invoice_id", "promise_date", "status", "note", "created_at"]],
                    hide_index=True,
                    alt=f"Promise-to-pay history for {selected_cust}",
                )
            else:
                st.caption("No promise-to-pay records logged for this buyer yet.")
        with p2:
            prof = c360["profile"]
            with st.form(f"c360_contact_{selected_cust}"):
                st.markdown("**Buyer Contact & Notes**")
                email = st.text_input("Email", value=prof["contact_email"])
                phone = st.text_input("Phone", value=prof["contact_phone"])
                notes = st.text_area("Account Notes", value=prof["notes"], height=80)
                if st.form_submit_button("Save Buyer Profile", type="primary"):
                    db.update_customer_profile(selected_cust, email=email, phone=phone, notes=notes)
                    db.log_activity("Updated buyer profile", f"Saved contact details for {selected_cust}", category="CUSTOMER", entity_id=selected_cust)
                    st.success("Buyer profile saved.")
                    st.rerun()


# ---------------- Screen 5: Payment & Promise Tracker ----------------

def _set_single_payment_preset(amount: float) -> None:
    st.session_state["pay_single_amount"] = round(float(amount), 2)


def page_payment_promise_tracker(db: FinSightDatabase, state: dict[str, Any]) -> None:
    invoices = state["invoices"]
    cur = state["currency"]
    s = state["summary"]
    open_invs = [i for i in invoices if float(i["outstanding_balance"]) > 0]

    _render_page_header(
        "Payment & Promise Tracker",
        "Log promise-to-pay dates or record single-invoice and on-account FIFO payments with automatic risk updates.",
        f"{len(open_invs)} open invoice(s)",
    )

    st.markdown(
        render_kpi_grid_html([
            ("Payments Received", format_inr(s["total_received"], cur), f"{len(state['payments'])} receipt(s) logged", "c-green"),
            ("Remaining Receivables", format_inr(s["total_outstanding"], cur), f"{s['open_invoices']} open invoice(s)", "c-sage"),
            ("Active Promises", str(s["promised_count"]), "Scheduled buyer commitments", "c-amber"),
            ("Overdue Balance", format_inr(s["overdue_exposure"], cur), f"{s['overdue_count']} overdue invoice(s)", "c-red"),
        ]),
        unsafe_allow_html=True,
    )

    if st.session_state.get("payment_flash"):
        st.success(st.session_state.pop("payment_flash"), icon=":material/check_circle:")

    if not open_invs:
        st.success("All active invoices are settled!")
    else:
        open_ids = [i["id"] for i in open_invs]
        default_id = st.session_state.get("selected_invoice_id", open_ids[0])
        if default_id not in open_ids:
            default_id = open_ids[0]
        handoff_inv = next(i for i in open_invs if i["id"] == default_id)
        min_30_target = round(float(handoff_inv["outstanding_balance"]) * 0.30, 2)

        st.markdown(
            f'<div class="fs-sync-banner">'
            f'<b>Active Invoice Handoff:</b> {esc(handoff_inv["id"])} · {esc(handoff_inv["customer"])} · '
            f'<b>{esc(format_inr(handoff_inv["outstanding_balance"], cur))} open</b> ({esc(handoff_inv.get("display_tag") or handoff_inv["risk"])}) '
            f'&nbsp;|&nbsp; 30% minimum partial-payment target to clear High Risk: <b>{esc(format_inr(min_30_target, cur))}</b>'
            f'</div>',
            unsafe_allow_html=True,
        )

        col_prom, col_pay = st.columns(2)

        with col_prom:
            with st.container(border=True):
                st.subheader("Log Promise-to-Pay", icon=":material/event:")
                prom_inv_id = st.selectbox(
                    "Invoice",
                    open_ids,
                    index=open_ids.index(default_id),
                    format_func=lambda iid: next(
                        f"{x['id']} · {x['customer']} · {format_inr(x['outstanding_balance'], cur)}"
                        for x in open_invs if x["id"] == iid
                    ),
                    key="prom_invoice_select",
                )
                prom_inv = next(i for i in open_invs if i["id"] == prom_inv_id)
                st.session_state["selected_invoice_id"] = prom_inv_id

                with st.form("promise_tracker_form"):
                    prom_date = st.date_input(
                        "Promised Payment Date",
                        value=date.fromisoformat(prom_inv["promise_date"]) if prom_inv["promise_date"] else date.today(),
                    )
                    prom_note = st.text_input("Follow-up Note", placeholder="Confirmed on phone / WhatsApp")
                    if st.form_submit_button("Save Promise Date", type="primary", width="stretch"):
                        db.save_promise(prom_inv["id"], prom_date.isoformat(), note=prom_note)
                        st.session_state["payment_flash"] = f"Promise date {prom_date.isoformat()} saved for {prom_inv['id']}."
                        st.rerun()

        with col_pay:
            with st.container(border=True):
                st.subheader("Record Payment", icon=":material/payments:")
                if "pay_alloc_mode" not in st.session_state or st.session_state["pay_alloc_mode"] not in (
                    "Single Invoice Receipt",
                    "On-Account Lump-Sum (FIFO)",
                ):
                    st.session_state["pay_alloc_mode"] = "Single Invoice Receipt"

                m1, m2 = st.columns(2)
                is_single = st.session_state["pay_alloc_mode"] == "Single Invoice Receipt"
                with m1:
                    with st.container(border=True):
                        st.markdown("**Single Invoice Receipt**")
                        st.caption("Apply payment directly to one invoice.")
                        if st.button(
                            "Active: Single Invoice" if is_single else "Select Single Invoice",
                            type="primary" if is_single else "secondary",
                            width="stretch",
                            key="btn_mode_single",
                        ):
                            st.session_state["pay_alloc_mode"] = "Single Invoice Receipt"
                            st.rerun()
                with m2:
                    with st.container(border=True):
                        st.markdown(
                            '**On-Account Lump-Sum** <span class="fs-badge b-on">FIFO</span>',
                            unsafe_allow_html=True,
                        )
                        st.caption("Auto-allocate across oldest open invoices.")
                        if st.button(
                            "Active: FIFO Lump-Sum" if not is_single else "Select FIFO Lump-Sum",
                            type="primary" if not is_single else "secondary",
                            width="stretch",
                            key="btn_mode_fifo",
                        ):
                            st.session_state["pay_alloc_mode"] = "On-Account Lump-Sum (FIFO)"
                            st.rerun()

                if is_single:
                    pay_inv_id = st.selectbox(
                        "Select Open Invoice",
                        open_ids,
                        index=open_ids.index(st.session_state.get("selected_invoice_id", default_id))
                        if st.session_state.get("selected_invoice_id", default_id) in open_ids
                        else 0,
                        format_func=lambda iid: next(
                            f"{x['id']} · {x['customer']} · {format_inr(x['outstanding_balance'], cur)} ({x.get('display_tag') or x['risk']})"
                            for x in open_invs if x["id"] == iid
                        ),
                        key="pay_single_invoice_select",
                    )
                    inv = next(i for i in open_invs if i["id"] == pay_inv_id)
                    st.session_state["selected_invoice_id"] = pay_inv_id
                    max_bal = float(inv["outstanding_balance"])

                    st.caption("Quick-Fill Presets")
                    qp1, qp2, qp3 = st.columns(3)
                    qp1.button(
                        "30% Min",
                        width="stretch",
                        key="btn_preset_30",
                        on_click=_set_single_payment_preset,
                        args=(round(max_bal * 0.30, 2),),
                    )
                    qp2.button(
                        "50%",
                        width="stretch",
                        key="btn_preset_50",
                        on_click=_set_single_payment_preset,
                        args=(round(max_bal * 0.50, 2),),
                    )
                    qp3.button(
                        "Full",
                        width="stretch",
                        key="btn_preset_full",
                        on_click=_set_single_payment_preset,
                        args=(round(max_bal, 2),),
                    )

                    if "pay_single_amount" not in st.session_state:
                        st.session_state["pay_single_amount"] = min(10000.0, max_bal)

                    pay_amt = st.number_input(
                        f"Payment Amount ({cur})",
                        step=500.0,
                        key="pay_single_amount",
                    )
                    cm, cd = st.columns(2)
                    pay_mode = cm.selectbox("Payment Mode", PAYMENT_MODES, key="pay_single_mode")
                    pay_date = cd.date_input("Payment Date", value=date.today(), key="pay_single_date")
                    pay_ref = st.text_input("Reference / UTR", key="pay_single_ref")

                    # Live validation & remaining-balance preview
                    valid_single = True
                    if pay_amt <= 0:
                        valid_single = False
                        st.error("Payment amount must be greater than ₹0.", icon=":material/error:")
                    elif pay_amt > max_bal + 1e-6:
                        valid_single = False
                        st.error(
                            f"Overpayment rejected: {format_inr(pay_amt, cur)} exceeds remaining balance of {format_inr(max_bal, cur)}.",
                            icon=":material/error:",
                        )
                    else:
                        rem_bal = round(max(0.0, max_bal - pay_amt), 2)
                        preview_copy = dict(inv)
                        preview_copy["outstanding_balance"] = rem_bal
                        preview_score = score_invoice(
                            preview_copy,
                            reference_date=date.today(),
                            high_threshold=state["high_threshold"],
                            watch_threshold=state["watch_threshold"],
                        )
                        tag_msg = preview_score["display_tag"]
                        if inv["risk"] == "HIGH" and preview_score["risk"] == "WATCH":
                            tag_msg = "HIGH → WATCH • PARTIAL PAID"
                        st.caption(
                            f"Live recalculation: {format_inr(max_bal, cur)} − {format_inr(pay_amt, cur)} = "
                            f"**{format_inr(rem_bal, cur)} remaining** ({tag_msg})"
                        )

                    if st.button("Save Payment Update", type="primary", width="stretch", key="btn_save_single_payment"):
                        if not valid_single:
                            st.error("Fix the payment amount before saving.", icon=":material/error:")
                        else:
                            updated = db.record_payment(
                                inv["id"],
                                pay_amt,
                                pay_mode,
                                pay_date.isoformat(),
                                reference=pay_ref,
                            )
                            new_scored = score_invoice(
                                updated,
                                reference_date=date.today(),
                                high_threshold=state["high_threshold"],
                                watch_threshold=state["watch_threshold"],
                            )
                            st.session_state["payment_flash"] = (
                                f"Saved {format_inr(pay_amt, cur)} ({pay_mode}) for {inv['id']}. "
                                f"Remaining balance: {format_inr(updated['outstanding_balance'], cur)} · Tag: {new_scored['display_tag']}."
                            )
                            st.rerun()

                else:
                    # On-Account (FIFO) across buyer's oldest open invoices
                    open_customers = sorted({i["customer"] for i in open_invs})
                    sel_cust = st.selectbox("Buyer (On-Account FIFO)", open_customers, key="pay_fifo_customer")
                    cust_open = sorted(
                        [i for i in open_invs if i["customer"] == sel_cust],
                        key=lambda x: (x["due_date"], x.get("invoice_date") or x["due_date"], x["id"]),
                    )
                    cust_total_open = round(sum(float(i["outstanding_balance"]) for i in cust_open), 2)

                    fifo_amt = st.number_input(
                        f"On-Account Receipt ({cur})",
                        value=min(25000.0, cust_total_open),
                        step=500.0,
                        key="pay_fifo_amount",
                    )
                    fm, fd = st.columns(2)
                    fifo_mode = fm.selectbox("Payment Mode", PAYMENT_MODES, key="pay_fifo_mode")
                    fifo_date = fd.date_input("Payment Date", value=date.today(), key="pay_fifo_date")
                    fifo_ref = st.text_input("Reference / UTR", key="pay_fifo_ref")

                    valid_fifo = True
                    if fifo_amt <= 0:
                        valid_fifo = False
                        st.error("On-account payment must be greater than ₹0.", icon=":material/error:")
                    elif fifo_amt > cust_total_open + 1e-6:
                        valid_fifo = False
                        st.error(
                            f"Overpayment rejected: {format_inr(fifo_amt, cur)} exceeds {sel_cust}'s total open balance ({format_inr(cust_total_open, cur)}).",
                            icon=":material/error:",
                        )
                    else:
                        rem_to_apply = round(float(fifo_amt), 2)
                        preview_parts = []
                        for ci in cust_open:
                            if rem_to_apply <= 1e-6:
                                break
                            c_bal = float(ci["outstanding_balance"])
                            alloc = round(min(rem_to_apply, c_bal), 2)
                            c_new = round(max(0.0, c_bal - alloc), 2)
                            c_copy = dict(ci)
                            c_copy["outstanding_balance"] = c_new
                            c_sc = score_invoice(
                                c_copy,
                                reference_date=date.today(),
                                high_threshold=state["high_threshold"],
                                watch_threshold=state["watch_threshold"],
                            )
                            preview_parts.append(f"{ci['id']}: −{format_inr(alloc, cur)} → {format_inr(c_new, cur)} ({c_sc['display_tag']})")
                            rem_to_apply = round(rem_to_apply - alloc, 2)
                        st.caption(
                            f"FIFO preview (new buyer balance {format_inr(cust_total_open - fifo_amt, cur)}): "
                            + " · ".join(preview_parts)
                        )

                    if st.button("Apply FIFO Payment", type="primary", width="stretch", key="btn_apply_fifo_payment"):
                        if not valid_fifo:
                            st.error("Fix the on-account payment amount before applying.", icon=":material/error:")
                        else:
                            res = db.record_on_account_fifo_payment(
                                sel_cust,
                                fifo_amt,
                                fifo_mode,
                                fifo_date.isoformat(),
                                reference=fifo_ref,
                            )
                            st.session_state["payment_flash"] = (
                                f"Applied {format_inr(res['total_applied'], cur)} ({fifo_mode}) FIFO for {sel_cust} across "
                                f"{len(res['allocations'])} invoice(s). Remaining buyer balance: {format_inr(res['remaining_customer_balance'], cur)}."
                            )
                            st.rerun()

    t_q, t_pay, t_prom = st.tabs(["Collection Priority Queue", "Payment History", "Promise History"])
    with t_q:
        pq_df = build_explained_priority_queue(invoices)
        if not pq_df.empty:
            st.dataframe(
                pq_df,
                hide_index=True,
                alt="Open invoices ranked by collection urgency and balance",
                column_config={"Outstanding": st.column_config.NumberColumn(format=f"{cur}%.0f")},
            )
        else:
            st.success("All invoices are settled.")
    with t_pay:
        if state["payments"]:
            st.dataframe(
                pd.DataFrame(state["payments"])[["invoice_id", "customer", "amount", "mode", "payment_date", "reference", "created_at"]],
                hide_index=True,
                alt="Logged payment receipts",
                column_config={"amount": st.column_config.NumberColumn("Amount", format=f"{cur}%.0f")},
            )
        else:
            st.caption("No payment receipts recorded yet.")
    with t_prom:
        if state["promises"]:
            st.dataframe(
                pd.DataFrame(state["promises"])[["invoice_id", "customer", "promise_date", "status", "note", "created_at"]],
                hide_index=True,
                alt="Promise-to-pay audit history",
            )
        else:
            st.caption("No promise-to-pay records logged yet.")


# ---------------- Screen 6: Owner Summary & Reports ----------------

def page_owner_summary_reports(db: FinSightDatabase, state: dict[str, Any]) -> None:
    invoices = state["invoices"]
    payments = state["payments"]
    s = state["summary"]
    cur = state["currency"]
    company = state["company_name"]

    _render_page_header(
        "Owner Summary & Reports",
        "Track Friday supplier payment coverage, exposure breakdown, and download PDF or Excel reports.",
        f"Collection rate: {s['collection_rate_pct']:.1f}%",
    )

    # Top "Last updated from Accountant Desk" sync banner
    desk_acts = [a for a in state["activity"] if str(a.get("category") or "").upper() in ("PAYMENT", "PROMISE", "IMPORT", "INVOICE")]
    latest = desk_acts[0] if desk_acts else (state["activity"][0] if state["activity"] else None)
    if latest:
        st.markdown(
            f'<div class="fs-sync-banner"><b>Last updated from Accountant Desk</b> ({esc(latest["created_at"])}): '
            f'<b>{esc(latest["action"])}</b> — {esc(latest["details"])}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="fs-sync-banner"><b>Last updated from Accountant Desk</b>: Initialized with current ledger snapshot.</div>',
            unsafe_allow_html=True,
        )

    # Interactive Close Friday's Gap — Priority Queue & Exposure Chart
    if st.session_state.get("owner_notify_flash"):
        st.success(st.session_state.pop("owner_notify_flash"), icon=":material/notifications_active:")

    col_tgt, col_exp = st.columns([1.15, 1.15])
    with col_tgt:
        with st.container(border=True, height="stretch"):
            st.markdown("**Close Friday's Gap — Priority Queue**")
            tc1, tc2 = st.columns([1.5, 0.7], vertical_alignment="bottom")
            target_val = tc1.number_input(
                f"Friday Supplier Payment Target ({cur})",
                min_value=0.0,
                value=float(state["friday_supplier_target"]),
                step=10000.0,
                key="owner_friday_target_input",
            )
            if tc2.button("Save Target", key="btn_save_friday_target", width="stretch"):
                db.update_setting("friday_supplier_target", str(round(target_val, 2)))
                db.log_activity("Updated Friday target", f"Set supplier target to {format_inr(target_val, cur)}.", category="SETTINGS")
                st.rerun()

            priority_gap_invs = sorted(
                [i for i in invoices if float(i["outstanding_balance"]) > 0 and i["risk"] in ("HIGH", "WATCH")],
                key=lambda x: (RISK_PRIORITY.get(x["risk"], 9), -x["score"], -x["outstanding_balance"]),
            )[:3]

            assumed_extra = 0.0
            if priority_gap_invs:
                st.caption("Toggle invoices expected to clear by Thursday to preview Friday coverage:")
                for q_inv in priority_gap_invs:
                    q_bal = float(q_inv["outstanding_balance"])
                    r_col1, r_col2, r_col3 = st.columns([1.45, 0.85, 0.75], vertical_alignment="center")
                    checked = r_col1.checkbox(
                        f"{q_inv['id']} · {q_inv['customer']} ({format_inr(q_bal, cur)})",
                        key=f"fri_assume_{q_inv['id']}",
                        help="Assume collected by Thursday",
                    )
                    if checked and not (q_inv["risk"] == "ON-TRACK" or q_inv.get("promise_date")):
                        assumed_extra += q_bal

                    tone = "overdue" if q_inv.get("is_overdue") else "polite"
                    nudge_msg = generate_reminder_message(q_inv, tone=tone)
                    r_col2.link_button(
                        "WhatsApp Nudge",
                        whatsapp_reminder_url(nudge_msg),
                        width="stretch",
                    )
                    if r_col3.button("Notify Staff", key=f"fri_notify_{q_inv['id']}", width="stretch"):
                        db.log_activity(
                            "Notified staff for collection",
                            f"{q_inv['id']} ({q_inv['customer']}) — {format_inr(q_bal, cur)}.",
                            category="INVOICE",
                            entity_id=q_inv["id"],
                        )
                        st.session_state["owner_notify_flash"] = f"Staff notified to follow up on {q_inv['id']} ({q_inv['customer']})."
                        st.rerun()

            expected_cash = float(s["expected_collection"])
            projected_cash = round(expected_cash + assumed_extra, 2)
            projected_gap = round(projected_cash - target_val, 2)
            cov_pct = min(1.0, projected_cash / target_val) if target_val > 0 else 1.0
            st.progress(cov_pct, text=f"Projected collection {format_inr(projected_cash, cur)} vs target {format_inr(target_val, cur)}")
            if projected_gap >= 0:
                st.markdown(
                    f'<span class="fs-badge b-on">Projected Surplus: +{esc(format_inr(projected_gap, cur))}</span>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<span class="fs-badge b-watch">Remaining Shortfall: -{esc(format_inr(abs(projected_gap), cur))}</span>',
                    unsafe_allow_html=True,
                )

    with col_exp:
        with st.container(border=True, height="stretch"):
            st.markdown("**Open Receivables Exposure vs Target**")
            exp_df = pd.DataFrame([
                {"Category": "On-Track & Promised", "Amount": s["on_track_exposure"], "Color": PALETTE["green"]},
                {"Category": "Unpromised Watch", "Amount": s["watch_exposure"], "Color": PALETTE["amber"]},
                {"Category": "High Risk", "Amount": s["high_risk_exposure"], "Color": PALETTE["red"]},
                {"Category": "Collected Cash", "Amount": s["total_received"], "Color": PALETTE["primary"]},
            ])
            fig_exp = go.Figure(
                data=[
                    go.Bar(
                        x=exp_df["Category"],
                        y=exp_df["Amount"],
                        marker_color=exp_df["Color"],
                        text=[format_inr(v, cur) for v in exp_df["Amount"]],
                        textposition="outside",
                        textfont=dict(color=PALETTE["text"]),
                    )
                ]
            )
            if target_val > 0:
                fig_exp.add_hline(
                    y=target_val,
                    line_dash="dash",
                    line_color=PALETTE["primary_light"],
                    annotation_text=f"Friday Target ({format_inr(target_val, cur)})",
                    annotation_position="top right",
                    annotation_font_color=PALETTE["primary_light"],
                )
            style_plotly(fig_exp, height=250)
            st.plotly_chart(
                fig_exp,
                width="stretch",
                alt="Receivables exposure breakdown by risk tier compared against Friday supplier payment target",
            )

    st.subheader("Download Reports", icon=":material/description:")
    if not invoices:
        st.info("No invoice records available to export.")
        return

    cust_df = compute_customer_analytics(invoices)
    monthly_df = compute_monthly_trends(invoices, payments)

    # Equal-height 2x2 report download grid
    r1_c1, r1_c2 = st.columns(2)
    with r1_c1:
        with st.container(border=True, height="stretch"):
            st.markdown("**1. Invoice Risk PDF**")
            st.caption("Risk score breakdown, factor chart, payment receipts, and promise history for one invoice.")
            rep_inv = st.selectbox("Select Invoice", [i["id"] for i in invoices], key="owner_rep_inv")
            inv_obj = next(i for i in invoices if i["id"] == rep_inv)
            st.space("stretch")
            if st.download_button(
                "Download Invoice Risk PDF",
                data=build_invoice_risk_pdf(inv_obj, db.list_payments(rep_inv), db.list_promises(rep_inv), company_name=company),
                file_name=f"finsight-invoice-{rep_inv}.pdf",
                mime="application/pdf",
                width="stretch",
                type="primary",
                key="dl_invoice_pdf",
            ):
                db.log_activity("Generated Invoice PDF", f"Invoice {rep_inv}", category="REPORT", entity_id=rep_inv)

    with r1_c2:
        with st.container(border=True, height="stretch"):
            st.markdown("**2. Customer 360° PDF**")
            st.caption("Buyer reliability grade, exposure summary, invoice ledger, and logged payments.")
            rep_cust = st.selectbox("Select Buyer", cust_df["Customer"].tolist(), key="owner_rep_cust")
            c_invs = [i for i in invoices if i["customer"] == rep_cust]
            c_prof = next((p for p in db.list_customers() if p["name"] == rep_cust), {})
            c_pays = [p for p in payments if p["invoice_id"] in {i["id"] for i in c_invs}]
            st.space("stretch")
            if st.download_button(
                "Download Customer 360° PDF",
                data=build_customer_risk_pdf(rep_cust, c_invs, c_prof, c_pays, company_name=company),
                file_name=f"finsight-customer360-{rep_cust.replace(' ', '_').lower()}.pdf",
                mime="application/pdf",
                width="stretch",
                type="primary",
                key="dl_customer_pdf",
            ):
                db.log_activity("Generated Customer 360° PDF", f"Buyer {rep_cust}", category="REPORT", entity_id=rep_cust)

    r2_c1, r2_c2 = st.columns(2)
    with r2_c1:
        with st.container(border=True, height="stretch"):
            st.markdown("**3. Business Risk Summary PDF**")
            st.caption("Portfolio KPIs, risk distribution charts, top buyer exposures, and priority follow-up queue.")
            st.caption(f"Covers {s['total_invoices']} invoice(s) totaling {format_inr(s['total_outstanding'], cur)} open.")
            st.space("stretch")
            if st.download_button(
                "Download Business Summary PDF",
                data=build_business_risk_pdf(s, invoices, cust_df, company_name=company),
                file_name=f"finsight-business-risk-{date.today().isoformat()}.pdf",
                mime="application/pdf",
                width="stretch",
                type="primary",
                key="dl_business_pdf",
            ):
                db.log_activity("Generated Business Risk PDF", f"{len(invoices)} invoices", category="REPORT")

    with r2_c2:
        with st.container(border=True, height="stretch"):
            st.markdown("**4. Monthly Financial PDF / Excel**")
            st.caption("Monthly receivables due, logged collections, and trend export in PDF or Excel (.xlsx).")
            months = sorted(
                {str(i["due_date"])[:7] for i in invoices if i.get("due_date")}
                | {str(p["payment_date"])[:7] for p in payments if p.get("payment_date")}
            ) or [date.today().strftime("%Y-%m")]
            rep_month = st.selectbox("Select Month", months, key="owner_rep_month")
            st.space("stretch")
            b_pdf, b_xlsx = st.columns(2)
            if b_pdf.download_button(
                "PDF Report",
                data=build_monthly_summary_pdf(rep_month, invoices, payments, monthly_df, company_name=company),
                file_name=f"finsight-monthly-{rep_month}.pdf",
                mime="application/pdf",
                width="stretch",
                type="primary",
                key="dl_monthly_pdf",
            ):
                db.log_activity("Generated Monthly PDF", f"Month {rep_month}", category="REPORT", entity_id=rep_month)
            if b_xlsx.download_button(
                "Excel (.xlsx)",
                data=build_monthly_summary_excel(rep_month, invoices, payments),
                file_name=f"finsight-monthly-{rep_month}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                width="stretch",
                key="dl_monthly_xlsx",
            ):
                db.log_activity("Generated Monthly Excel", f"Month {rep_month}", category="REPORT", entity_id=rep_month)


# ---------------- Screen 7: Feedback ----------------

def page_feedback(db: FinSightDatabase, _state: dict[str, Any]) -> None:
    _render_page_header(
        "Feedback",
        "Share usability feedback on any workflow and monitor live team ratings across FinSight RiskTag.",
        "USER FEEDBACK",
    )

    if st.session_state.pop("_reset_fb_form", False):
        st.session_state["fb_comment"] = ""
        st.session_state["fb_submitted_by"] = ""
        st.session_state["fb_stars"] = 4

    if st.session_state.get("feedback_flash"):
        st.success(st.session_state.pop("feedback_flash"), icon=":material/check_circle:")

    col_left, col_right = st.columns([1.05, 1.0], gap="medium")

    with col_left:
        with st.container(border=True):
            st.subheader("Share Your Feedback", icon=":material/rate_review:")
            star_idx = st.feedback("stars", default=4, key="fb_stars")
            rating_val = (int(star_idx) + 1) if star_idx is not None else None
            if rating_val is not None:
                stars_vis = ("★" * rating_val) + ("☆" * (5 - rating_val))
                st.markdown(
                    f'<div class="fs-star-readout"><span class="fs-star-gold">{stars_vis}</span>'
                    f' &nbsp;<b>{rating_val} out of 5 stars</b></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="fs-star-readout">Select 1 to 5 stars above to submit.</div>',
                    unsafe_allow_html=True,
                )

            category = st.selectbox("Module / Area", FEEDBACK_CATEGORIES, key="fb_category")
            comment = st.text_area(
                "Comments (Optional)",
                placeholder="Share what worked well or what we should improve...",
                height=105,
                key="fb_comment",
            )
            is_anon = st.checkbox("Keep this feedback anonymous", value=True, key="fb_anonymous")
            submitted_by = ""
            if not is_anon:
                submitted_by = st.text_input(
                    "Name / Role (Optional)",
                    placeholder="e.g., Priya · Accounts Lead",
                    key="fb_submitted_by",
                )

            if st.button("Submit Feedback", type="primary", width="stretch", key="btn_submit_feedback"):
                if rating_val is None:
                    st.error("Please select a star rating from 1 to 5 before submitting.", icon=":material/error:")
                else:
                    saved = db.add_feedback(
                        rating_val,
                        category,
                        comment,
                        is_anonymous=is_anon,
                        submitted_by=submitted_by,
                    )
                    st.toast("Feedback saved — thank you!", icon=":material/check_circle:")
                    st.session_state["feedback_flash"] = (
                        f"Submitted {saved['rating']}/5 stars for {saved['category']} ({saved['submitted_by']})."
                    )
                    st.session_state["_reset_fb_form"] = True
                    st.rerun()

    with col_right:
        fb_sum = db.get_feedback_summary()
        with st.container(border=True):
            st.markdown(
                """
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.75rem;">
                    <h3 style="margin:0;font-size:1.08rem;">Feedback Summary</h3>
                    <span class="fs-pill">Live Summary</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                render_kpi_grid_html(
                    [
                        ("Average Rating", f"{fb_sum['average_rating']:.1f}", f"★ {fb_sum['average_rating']:.1f} / 5.0", "c-amber"),
                        ("Total Feedbacks", str(fb_sum["total_count"]), "Saved responses", "c-blue"),
                        ("% Positive", f"{fb_sum['positive_pct']:.0f}%", f"{fb_sum['positive_count']} rated 4★+", "c-green"),
                    ],
                    cols=3,
                ),
                unsafe_allow_html=True,
            )

            st.markdown("**Rating Distribution**")
            dist_html = []
            for row in fb_sum["distribution"]:
                dist_html.append(
                    f'<div class="fs-dist-row">'
                    f'<span><span class="fs-star-gold">★</span> {row["stars"]}</span>'
                    f'<div class="fs-dist-track"><div class="fs-dist-fill" style="width:{row["pct"]:.1f}%;"></div></div>'
                    f'<span class="fs-dist-pct">{row["pct"]:.0f}% ({row["count"]})</span>'
                    f'</div>'
                )
            st.markdown("".join(dist_html), unsafe_allow_html=True)

            st.space("small")
            with st.expander("Recent Comments (Latest 3)", expanded=True):
                recent = fb_sum["recent_comments"]
                if not recent:
                    st.caption("No written comments yet.")
                else:
                    for item in recent:
                        gold = "★" * item["rating"]
                        st.markdown(
                            f'<div class="fs-fb-comment">'
                            f'<div class="fs-fb-meta">'
                            f'<span><span class="fs-star-gold">{gold}</span> &nbsp;<b>{esc(item["category"])}</b></span>'
                            f'<span>{esc(item["author"])} · {esc(item["created_at"][:10])}</span>'
                            f'</div>'
                            f'<div class="fs-fb-text">{esc(item["comment"])}</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )


# ---------------- Main App Shell ----------------

def main() -> None:
    db = get_database()
    state = load_app_state(db)
    st.markdown(build_css(), unsafe_allow_html=True)

    if "nav_page" not in st.session_state or st.session_state["nav_page"] not in NAV_PAGES:
        st.session_state["nav_page"] = NAV_PAGES[0]
    if "sidebar_nav_radio" not in st.session_state:
        st.session_state["sidebar_nav_radio"] = st.session_state["nav_page"]
    elif st.session_state.pop("_sync_nav_to_radio", False):
        st.session_state["sidebar_nav_radio"] = st.session_state["nav_page"]
    if "uploader_nonce" not in st.session_state:
        st.session_state["uploader_nonce"] = 0

    with st.sidebar:
        st.markdown(
            f"""
            <div class="fs-brand">
                <div class="fs-logo-mark">FR</div>
                <div>
                    <div class="fs-brand-name">FinSight RiskTag</div>
                    <div class="fs-brand-tag">V2.1 · ITERATED</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        selected = st.radio(
            "Navigation",
            NAV_PAGES,
            key="sidebar_nav_radio",
            label_visibility="collapsed",
        )
        st.session_state["nav_page"] = selected

        st.markdown('<div class="fs-side-spacer"></div><div class="fs-side-footer">', unsafe_allow_html=True)
        if st.button("Reset Demo", icon=":material/restart_alt:", key="sidebar_reset_demo", width="stretch"):
            db.reset_to_demo()
            st.session_state.pop("trained_ml_bundle", None)
            st.session_state.pop("import_error", None)
            st.session_state.pop("selected_invoice_id", None)
            st.session_state.pop("feedback_flash", None)
            st.session_state["uploader_nonce"] = int(st.session_state.get("uploader_nonce", 0)) + 1
            _go_to(NAV_PAGES[0])
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    page = st.session_state["nav_page"]
    if page == "Overview & Import":
        page_overview_import(db, state)
    elif page == "Invoice Risk":
        page_invoice_risk(db, state)
    elif page == "What-If Simulator":
        page_what_if_simulator(db, state)
    elif page == "Customer 360°":
        page_customer_360(db, state)
    elif page == "Payment & Promise Tracker":
        page_payment_promise_tracker(db, state)
    elif page == "Owner Summary & Reports":
        page_owner_summary_reports(db, state)
    elif page == "Feedback":
        page_feedback(db, state)


if __name__ == "__main__":
    main()
