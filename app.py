"""FinSight RiskTag — Industry-Level Financial Risk Intelligence System.

Preserves all existing features (19 sample invoices, risk classification, search/sort,
invoice details, promise-to-pay, partial payments, Owner Cash Summary, CSV import/export,
ML models, SQLite/Postgres persistence, PDF reports, Light/Dark themes) while adding:
  1. Executive Summary & Business Performance Score
  2. Customer 360° Profile
  3. Standard Invoice Aging Analysis (0–30, 31–60, 61–90, 90+ days)
  4. Transparent Cash Flow Forecasting (actual vs projected)
  5. Read-Only What-If Risk Simulator
  6. Explainable AI (Permutation Importance + Local Attribution)
  7. Categorized Activity & Audit Log
  8. Smart Notification Center
  9. Data Quality Monitor
  10. Strict Interactive Demo vs. Live Mode separation
  11. Customer × Risk Factor Heatmap
  12. Explained Collection Priority Engine
"""

from __future__ import annotations

from datetime import date, datetime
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
    REQUIRED_COLUMNS,
    format_date_display,
    format_inr,
)
from finsight.csv_utils import (
    CSVValidationError,
    export_invoices_csv_bytes,
    generate_historical_template_csv_bytes,
    generate_sample_csv_bytes,
    parse_and_validate_invoices_csv,
    parse_historical_outcomes_csv,
)
from finsight.database import (
    FinSightDatabase,
    backend_status,
    get_configured_database_url,
    get_db_path,
)
from finsight.intelligence import (
    build_customer_360_profile,
    build_explained_priority_queue,
    build_risk_heatmap_matrix,
    compute_business_performance_score,
    compute_cash_flow_forecast,
    compute_standard_aging,
    run_data_quality_audit,
    simulate_invoice_risk,
)
from finsight.ml_analytics import (
    check_delay_regression_eligibility,
    check_ml_eligibility,
    collect_labeled_training_data,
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
    RISK_PRIORITY,
    enrich_invoices,
    generate_reminder_message,
    generate_smart_alerts,
)
from finsight.ui_theme import (
    build_css,
    esc,
    get_tokens,
    render_badge_html,
    render_kpi_grid_html,
    style_plotly,
)

# ---------------- Page Config ----------------

st.set_page_config(
    page_title=f"{APP_NAME} — {APP_TAGLINE}",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_PAGES = [
    "Executive Summary",
    "Overview",
    "Invoice Management",
    "What-If Simulator",
    "AI Risk Analytics",
    "Customer 360°",
    "Payment Tracking",
    "Reports & Downloads",
    "Data Management",
    "Settings",
]

NAV_ICONS = {
    "Executive Summary": "🏛️",
    "Overview": "📊",
    "Invoice Management": "🧾",
    "What-If Simulator": "🎛️",
    "AI Risk Analytics": "🤖",
    "Customer 360°": "🏢",
    "Payment Tracking": "💳",
    "Reports & Downloads": "📄",
    "Data Management": "🗄️",
    "Settings": "⚙️",
}


# ---------------- Database & State ----------------

@st.cache_resource
def _get_database_cached(db_key: str) -> FinSightDatabase:
    db = FinSightDatabase()
    db.ensure_seeded()
    return db


def get_database() -> FinSightDatabase:
    from pathlib import Path

    db_mod_path = Path(__file__).resolve().parent / "finsight" / "database.py"
    try:
        mod_mtime = db_mod_path.stat().st_mtime_ns
    except OSError:
        mod_mtime = 0
    db_key = f"{get_db_path()}|{get_configured_database_url() or ''}|{mod_mtime}"
    db = _get_database_cached(db_key)
    # Guard against stale in-memory instances across Streamlit hot-reloads
    if not hasattr(db, "count_by_scope") or not hasattr(db, "restore_backup_json"):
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
    rem_days = int(float(settings.get("reminder_window_days", "7")))
    currency = settings.get("currency_symbol", "₹")
    company = settings.get("company_name", APP_NAME)
    theme_mode = settings.get("theme_mode", "dark")
    if theme_mode not in ("dark", "light"):
        theme_mode = "dark"
    workspace_mode = settings.get("workspace_mode", "all")
    if workspace_mode not in ("all", "live", "demo"):
        workspace_mode = "all"

    scope_counts = db.count_by_scope()
    raw_invoices = db.list_invoices(scope=workspace_mode)
    scoped_ids = {i["id"] for i in raw_invoices}

    enriched = enrich_invoices(
        raw_invoices,
        reference_date=date.today(),
        high_threshold=high_thr,
        watch_threshold=watch_thr,
    )
    all_payments = db.list_payments()
    all_promises = db.list_promises()
    payments = [p for p in all_payments if p["invoice_id"] in scoped_ids]
    promises = [pr for pr in all_promises if pr["invoice_id"] in scoped_ids]
    activity = db.list_activity(limit=80)
    summary = compute_portfolio_summary(enriched)
    alerts = generate_smart_alerts(enriched, reminder_window_days=rem_days)
    perf = compute_business_performance_score(enriched, summary)
    is_demo = (workspace_mode == "demo") or (bool(enriched) and all(int(i.get("is_demo") or 0) == 1 or i.get("source") == "demo" for i in enriched))

    return {
        "settings": settings,
        "high_threshold": high_thr,
        "watch_threshold": watch_thr,
        "reminder_window_days": rem_days,
        "currency": currency,
        "company_name": company,
        "theme_mode": theme_mode,
        "workspace_mode": workspace_mode,
        "scope_counts": scope_counts,
        "raw_invoices": raw_invoices,
        "invoices": enriched,
        "payments": payments,
        "promises": promises,
        "all_payments": all_payments,
        "all_promises": all_promises,
        "activity": activity,
        "summary": summary,
        "alerts": alerts,
        "performance": perf,
        "is_demo": is_demo,
    }


def _go_to(page: str, invoice_id: str | None = None, search: str | None = None) -> None:
    st.session_state["nav_page"] = page
    if invoice_id:
        st.session_state["selected_invoice_id"] = invoice_id
    if search is not None:
        st.session_state["inv_search_prefill"] = search


def _mode_pill(state: dict[str, Any]) -> tuple[str, str]:
    wm = state["workspace_mode"]
    cnt = state["summary"]["total_invoices"]
    if wm == "demo":
        return (f"DEMO SANDBOX · {cnt} SAMPLE", "fs-pill-demo")
    if wm == "live":
        return (f"LIVE RECORDS · {cnt}", "fs-pill-live")
    if state["is_demo"]:
        return (f"SAMPLE DATA · {cnt}", "fs-pill-demo")
    return (f"ALL RECORDS · {cnt}", "fs-pill-live")


def _render_topbar(title: str, subtitle: str, pills: list[tuple[str, str]] | None = None) -> None:
    pill_html = "".join(f'<span class="fs-pill {cls}">{esc(label)}</span>' for label, cls in (pills or []))
    st.markdown(
        f"""
        <div class="fs-topbar">
            <div>
                <h1 class="fs-title">{esc(title)}</h1>
                <div class="fs-subtitle">{esc(subtitle)}</div>
            </div>
            <div class="fs-topbar-right">{pill_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _invoice_df(items: list[dict[str, Any]]) -> pd.DataFrame:
    if not items:
        return pd.DataFrame()
    return pd.DataFrame([
        {
            "Invoice ID": i["id"],
            "Customer": i["customer"],
            "Source": "Demo" if (int(i.get("is_demo") or 0) == 1 or i.get("source") == "demo") else "Live",
            "Amount": i["amount"],
            "Outstanding": i["outstanding_balance"],
            "Due Date": i["due_date"],
            "Due Status": i["due_status"],
            "Risk Tag": "HIGH RISK" if i["risk"] == "HIGH" else ("WATCH" if i["risk"] == "WATCH" else i["risk"]),
            "Risk Tier": i["risk_tier"],
            "Score": int(i["score"]),
            "Promise Date": i["promise_date"] or "—",
        }
        for i in items
    ])


def _toggle_theme(db: FinSightDatabase, current_mode: str) -> None:
    next_mode = "light" if current_mode == "dark" else "dark"
    db.update_setting("theme_mode", next_mode)
    st.rerun()


def _render_header_utilities(db: FinSightDatabase, state: dict[str, Any]) -> None:
    alerts = state["alerts"]
    urgent = len(alerts["broken_promises"]) + len(alerts["overdue"])
    upcoming = len(alerts["upcoming"])
    total_n = urgent + upcoming
    today_label = date.today().strftime("%a, %d %b %Y")

    c_greet, c_search, c_notif, c_theme = st.columns([1.85, 1.45, 0.72, 0.58])
    with c_greet:
        st.markdown(
            f"<div style='padding-top:0.2rem;'>"
            f"<span style='font-size:0.78rem;opacity:0.72;'>{esc(today_label)}</span><br>"
            f"<span style='font-size:0.95rem;font-weight:700;'>FinSight Financial Risk Intelligence</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
    with c_search:
        q = st.text_input(
            "Quick Search",
            placeholder="🔎 Jump to invoice ID or customer...",
            label_visibility="collapsed",
            key="global_quick_search",
        )
        if q.strip():
            hit = next(
                (i for i in state["invoices"] if q.strip().lower() in i["id"].lower() or q.strip().lower() in i["customer"].lower()),
                None,
            )
            if hit and st.button(f"Open {hit['id']} ({hit['customer']})", key="global_search_go", width="stretch"):
                _go_to("Invoice Management", invoice_id=hit["id"], search=q.strip())
                st.rerun()
    with c_notif:
        with st.popover(f"🔔 {total_n}", width="stretch"):
            st.markdown(f"**Smart Notification Center** ({urgent} urgent · {upcoming} upcoming)")
            if not total_n:
                st.success("No overdue, missed promise, or upcoming alerts.")
            else:
                for a in alerts["broken_promises"][:3]:
                    st.markdown(f'<div class="fs-alert"><b>Missed Promise:</b> {esc(a["message"])}</div>', unsafe_allow_html=True)
                for a in alerts["overdue"][:4]:
                    st.markdown(f'<div class="fs-alert"><b>Overdue:</b> {esc(a["message"])}</div>', unsafe_allow_html=True)
                for a in alerts["upcoming"][:3]:
                    st.markdown(f'<div class="fs-alert fs-alert-warn"><b>Upcoming:</b> {esc(a["message"])}</div>', unsafe_allow_html=True)
                for a in alerts["high_risk_customers"][:2]:
                    st.markdown(f'<div class="fs-alert fs-alert-info"><b>High-Risk Customer:</b> {esc(a["message"])}</div>', unsafe_allow_html=True)
    with c_theme:
        if st.button("☀️ Light" if state["theme_mode"] == "dark" else "🌙 Dark", key="topbar_theme_toggle", width="stretch"):
            _toggle_theme(db, state["theme_mode"])


# ---------------- Page 1: Executive Summary ----------------

def page_executive_summary(db: FinSightDatabase, state: dict[str, Any]) -> None:
    s = state["summary"]
    perf = state["performance"]
    cur = state["currency"]
    invoices = state["invoices"]
    theme = state["theme_mode"]

    _render_header_utilities(db, state)
    _render_topbar(
        "Executive Summary",
        "Board-level receivables health, Business Performance Score, aging exposure, and downloadable reports.",
        [_mode_pill(state), (f"HEALTH GRADE: {perf['grade']}", "fs-pill-live" if perf["overall_score"] >= 70 else "fs-pill-demo")],
    )

    if not invoices:
        st.info("No invoices in the current workspace mode. Switch to **Demo Sandbox** in the sidebar or import real records in **Data Management**.")
        return

    cust_df = compute_customer_analytics(invoices)
    st.markdown(
        render_kpi_grid_html([
            ("Performance Score", f"{perf['overall_score']:.1f} / 100", perf["grade"], "c-cyan", "🏆"),
            ("Total Outstanding", format_inr(s["total_outstanding"], cur), f"Of {format_inr(s['total_billed'], cur)} billed", "c-blue", "💰"),
            ("Collection Efficiency", f"{perf['collection_efficiency_pct']:.1f}%", f"{format_inr(s['total_received'], cur)} collected", "c-green", "📈"),
            ("Overdue Ratio", f"{perf['overdue_ratio_pct']:.1f}%", f"{s['overdue_count']} overdue invoice(s)", "c-red" if perf["overdue_ratio_pct"] > 15 else "c-amber", "⏰"),
            ("Recovery Rate", f"{perf['recovery_rate_pct']:.1f}%", "On matured invoices", "c-green" if perf["recovery_rate_pct"] >= 70 else "c-amber", "🔄"),
        ], cols=5),
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.05, 1.0])
    with col_left:
        comp_df = pd.DataFrame(perf["components"])
        fig_p = px.bar(
            comp_df,
            x="Score",
            y="Metric",
            orientation="h",
            text="Score",
            color="Score",
            range_color=[0, 100],
            color_continuous_scale=["#ef4444", "#f59e0b", "#10b981"],
        )
        fig_p.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_p.update_layout(coloraxis_showscale=False, xaxis=dict(range=[0, 115]), yaxis=dict(autorange="reversed"))
        style_plotly(fig_p, theme_mode=theme, height=290, title="Business Performance Score Components")
        st.plotly_chart(fig_p, width="stretch")

    with col_right:
        aging_df = compute_standard_aging(invoices)
        fig_ag = px.bar(
            aging_df,
            x="Aging Bucket",
            y="Outstanding Balance",
            text="Share %",
            color="Aging Bucket",
            color_discrete_sequence=["#10b981", "#f59e0b", "#f97316", "#ef4444", "#991b1b"],
        )
        fig_ag.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_ag.update_layout(showlegend=False)
        style_plotly(fig_ag, theme_mode=theme, height=290, title="Invoice Aging Analysis (0–30 / 31–60 / 61–90 / 90+)")
        st.plotly_chart(fig_ag, width="stretch")

    # Monthly performance & download row
    monthly_df = compute_monthly_trends(invoices, state["payments"])
    if not monthly_df.empty:
        fig_mt = go.Figure()
        fig_mt.add_trace(go.Bar(x=monthly_df["Month"], y=monthly_df["Due"], name="Due Amount", marker_color="#3b82f6"))
        fig_mt.add_trace(go.Bar(x=monthly_df["Month"], y=monthly_df["Outstanding"], name="Outstanding", marker_color="#ef4444"))
        fig_mt.add_trace(go.Scatter(x=monthly_df["Month"], y=monthly_df["Payments Received"], name="Actual Received", mode="lines+markers", line=dict(color="#22d3ee", width=3)))
        fig_mt.update_layout(barmode="group")
        style_plotly(fig_mt, theme_mode=theme, height=300, title="Monthly Risk & Collection Performance Trends")
        st.plotly_chart(fig_mt, width="stretch")

    # Executive Takeaways + One-Click Downloads
    ex1, ex2 = st.columns([1.4, 1.0])
    with ex1:
        st.markdown(
            f"""
            <div class="fs-card">
                <h3>Executive Summary Brief</h3>
                <p>Portfolio holds <b>{s['total_invoices']}</b> invoice(s) with <b>{esc(format_inr(s['total_outstanding'], cur))}</b> open
                   and <b>{esc(format_inr(s['high_risk_exposure'], cur))}</b> exposed to High Risk accounts.
                   High-risk containment stands at <b>{perf['high_risk_containment_pct']:.1f}%</b>.
                   Focus follow-ups on the top-ranked overdue and unpromised balances in the <b>Collection Priority Engine</b>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with ex2:
        d1, d2 = st.columns(2)
        exec_pdf = build_business_risk_pdf(s, invoices, cust_df, company_name=state["company_name"])
        if d1.download_button(
            "📄 Executive PDF",
            data=exec_pdf,
            file_name=f"finsight-executive-report-{date.today().isoformat()}.pdf",
            mime="application/pdf",
            width="stretch",
            type="primary",
        ):
            db.log_activity("Exported Executive PDF", f"Business risk report ({s['total_invoices']} invoices).", category="REPORT")
        d2.download_button(
            "📥 Summary CSV",
            data=export_invoices_csv_bytes(invoices),
            file_name=f"finsight-summary-{date.today().isoformat()}.csv",
            mime="text/csv",
            width="stretch",
        )


# ---------------- Page 2: Overview ----------------

def page_overview(db: FinSightDatabase, state: dict[str, Any]) -> None:
    s = state["summary"]
    cur = state["currency"]
    invoices = state["invoices"]
    alerts = state["alerts"]
    theme = state["theme_mode"]

    _render_header_utilities(db, state)
    _render_topbar(
        f"{state['company_name']} — Overview",
        "Operational receivables snapshot, exposure bar, quick actions, smart alerts, and recent activity.",
        [_mode_pill(state), ("ACTUAL PORTFOLIO DATA", "")],
    )

    latest_act = state["activity"][0] if state["activity"] else None
    if latest_act:
        st.markdown(
            f'<div class="fs-handoff"><b>Latest update</b> ({esc(latest_act["created_at"])}): '
            f'<b>{esc(latest_act["action"])}</b> — {esc(latest_act["details"])}</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        render_kpi_grid_html([
            ("Total Outstanding", format_inr(s["total_outstanding"], cur), f"Of {format_inr(s['total_billed'], cur)} billed", "c-blue", "💰"),
            ("Total Invoices", str(s["total_invoices"]), f"{s['open_invoices']} open · {s['settled_invoices']} settled", "c-cyan", "🧾"),
            ("High Risk", str(s["high_count"]), f"{format_inr(s['high_risk_exposure'], cur)} exposed", "c-red", "🚨"),
            ("Overdue Invoices", str(s["overdue_count"]), f"{format_inr(s['overdue_exposure'], cur)} overdue", "c-amber", "⏰"),
            ("Collection Rate", f"{s['collection_rate_pct']:.1f}%", f"{format_inr(s['total_received'], cur)} received", "c-green", "📈"),
        ], cols=5),
        unsafe_allow_html=True,
    )

    open_exp_total = s["on_track_exposure"] + s["watch_exposure"] + s["high_risk_exposure"]
    pct_exp = (s["on_track_exposure"] / open_exp_total * 100) if open_exp_total > 0 else 0
    pct_wat = (s["watch_exposure"] / open_exp_total * 100) if open_exp_total > 0 else 0
    pct_hi = (s["high_risk_exposure"] / open_exp_total * 100) if open_exp_total > 0 else 0
    st.markdown(
        f"""
        <div class="fs-card">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.6rem;">
                <h3 style="margin:0;">Receivables Exposure Bar &amp; Expected Collection</h3>
                <span style="font-size:0.84rem;font-weight:700;" class="c-green">Expected Cash: {esc(format_inr(s['expected_collection'], cur))}</span>
            </div>
            <div class="fs-exp-bar">
                <div class="fs-exp-seg" style="width:{pct_exp:.2f}%;background:#10b981;"></div>
                <div class="fs-exp-seg" style="width:{pct_wat:.2f}%;background:#f59e0b;"></div>
                <div class="fs-exp-seg" style="width:{pct_hi:.2f}%;background:#ef4444;"></div>
            </div>
            <div class="fs-exp-legend">
                <span>🟢 <b>Expected / Promised:</b> {esc(format_inr(s['on_track_exposure'], cur))} ({pct_exp:.1f}%)</span>
                <span>🟡 <b>Watch:</b> {esc(format_inr(s['watch_exposure'], cur))} ({pct_wat:.1f}%)</span>
                <span>🔴 <b>High-Risk:</b> {esc(format_inr(s['high_risk_exposure'], cur))} ({pct_hi:.1f}%)</span>
                <span>Count: {s['high_count']} High · {s['watch_count']} Watch · {s['on_track_count']} On-Track</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    qa1, qa2, qa3, qa4, qa5 = st.columns(5)
    if qa1.button("🧾 Invoices", width="stretch"):
        _go_to("Invoice Management"); st.rerun()
    if qa2.button("🎛️ What-If Simulator", width="stretch"):
        _go_to("What-If Simulator"); st.rerun()
    if qa3.button("💳 Record Payment", width="stretch"):
        _go_to("Payment Tracking"); st.rerun()
    if qa4.button("🤖 AI Analytics", width="stretch"):
        _go_to("AI Risk Analytics"); st.rerun()
    if qa5.button("📥 Data & Audit", width="stretch"):
        _go_to("Data Management"); st.rerun()

    if not invoices:
        st.info("No invoices in the current mode. Switch workspace mode in the sidebar or import a CSV in **Data Management**.")
        return

    c1, c2 = st.columns(2)
    with c1:
        risk_counts = pd.DataFrame([
            {"Category": "High Risk", "Count": s["high_count"], "Color": "#ef4444"},
            {"Category": "Watch (Med)", "Count": s["watch_count"], "Color": "#f59e0b"},
            {"Category": "On-Track (Low)", "Count": sum(1 for i in invoices if i["risk"] == "ON-TRACK"), "Color": "#10b981"},
            {"Category": "Settled", "Count": s["settled_invoices"], "Color": "#3b82f6"},
        ])
        fig_d = go.Figure(data=[go.Pie(
            labels=risk_counts["Category"], values=risk_counts["Count"], hole=0.6,
            marker=dict(colors=risk_counts["Color"], line=dict(color="#0b1628" if theme == "dark" else "#ffffff", width=2)),
            textinfo="label+value",
        )])
        style_plotly(fig_d, theme_mode=theme, height=290, title="Risk Distribution")
        st.plotly_chart(fig_d, width="stretch")

    with c2:
        aging_df = compute_standard_aging(invoices)
        fig_ag = px.bar(
            aging_df, x="Aging Bucket", y="Outstanding Balance", text="Invoices",
            color="Aging Bucket",
            color_discrete_sequence=["#10b981", "#f59e0b", "#f97316", "#ef4444", "#991b1b"],
        )
        fig_ag.update_traces(texttemplate="%{text} inv", textposition="outside")
        fig_ag.update_layout(showlegend=False)
        style_plotly(fig_ag, theme_mode=theme, height=290, title="Invoice Aging (0–30 / 31–60 / 61–90 / 90+)")
        st.plotly_chart(fig_ag, width="stretch")

    b1, b2 = st.columns([1.08, 1.0])
    with b1:
        st.markdown('<div class="fs-section-title">📌 Priority Invoice Snapshot</div>', unsafe_allow_html=True)
        priority = sorted(invoices, key=lambda i: (RISK_PRIORITY.get(i["risk"], 9), -i["score"], -i["outstanding_balance"]))[:6]
        st.dataframe(
            _invoice_df(priority)[["Invoice ID", "Customer", "Outstanding", "Due Date", "Risk Tag", "Score"]],
            width="stretch", hide_index=True,
            column_config={
                "Outstanding": st.column_config.NumberColumn(format=f"{cur}%.0f"),
                "Score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d/100"),
            },
        )
    with b2:
        st.markdown('<div class="fs-section-title">🔔 Smart Notification Center</div>', unsafe_allow_html=True)
        has_alerts = any(alerts[k] for k in ("broken_promises", "overdue", "upcoming", "high_risk_customers"))
        if not has_alerts:
            st.markdown('<div class="fs-alert fs-alert-ok">All clear — no urgent overdue or missed-promise alerts.</div>', unsafe_allow_html=True)
        else:
            for a in alerts["broken_promises"][:2]:
                st.markdown(f'<div class="fs-alert"><b>Missed Promise:</b> {esc(a["message"])}</div>', unsafe_allow_html=True)
            for a in alerts["overdue"][:3]:
                st.markdown(f'<div class="fs-alert"><b>Overdue:</b> {esc(a["message"])}</div>', unsafe_allow_html=True)
            for a in alerts["upcoming"][:2]:
                st.markdown(f'<div class="fs-alert fs-alert-warn"><b>Upcoming:</b> {esc(a["message"])}</div>', unsafe_allow_html=True)
            urgent_ids = list(dict.fromkeys([a["invoice_id"] for a in alerts["broken_promises"][:2] + alerts["overdue"][:2]]))
            if urgent_ids:
                with st.expander("📋 Ready-to-copy payment reminders"):
                    for uid in urgent_ids:
                        u_inv = next((x for x in invoices if x["id"] == uid), None)
                        if u_inv:
                            tone = "promise" if u_inv.get("is_broken_promise") else "overdue"
                            st.caption(f"**{uid} ({u_inv['customer']})**")
                            st.code(generate_reminder_message(u_inv, tone=tone), language=None)


# ---------------- Page 3: Invoice Management ----------------

def page_invoice_management(db: FinSightDatabase, state: dict[str, Any]) -> None:
    invoices = state["invoices"]
    cur = state["currency"]
    theme = state["theme_mode"]

    _render_topbar(
        "Invoice Management",
        "Filter by risk or payment status, inspect score factors, copy reminders, or add new invoices.",
        [_mode_pill(state)],
    )

    tab_list, tab_add = st.tabs(["📋 Invoice Ledger & Detail View", "➕ Create New Invoice"])

    with tab_list:
        if not invoices:
            st.info("No invoices in current view. Add one in the next tab or import CSV in **Data Management**.")
            return
        f1, f2, f3, f4 = st.columns([1.3, 1.5, 1.15, 0.85])
        risk_filter = f1.selectbox("Filter", ["All invoices", "High risk", "Medium risk", "Low risk", "Overdue", "Paid"])
        prefill = st.session_state.pop("inv_search_prefill", "")
        search_q = f2.text_input("Search", value=prefill, placeholder="Invoice ID or customer...")
        sort_by = f3.selectbox("Sort By", ["Risk Priority", "Collection Priority", "Due Date Soonest", "Highest Amount", "Highest Balance"])
        f4.write(""); f4.write("")
        if f4.download_button("⬇️ Export CSV", data=export_invoices_csv_bytes(invoices), file_name="finsight-risk-updated.csv", mime="text/csv", width="stretch"):
            db.log_activity("Exported Invoices CSV", f"Exported {len(invoices)} invoice(s).", category="EXPORT")

        q = search_q.strip().lower()
        def _ok(inv: dict[str, Any]) -> bool:
            if risk_filter == "High risk": return inv["risk"] == "HIGH"
            if risk_filter == "Medium risk": return inv["risk"] == "WATCH"
            if risk_filter == "Low risk": return inv["risk"] == "ON-TRACK"
            if risk_filter == "Overdue": return bool(inv.get("is_overdue"))
            if risk_filter == "Paid": return inv["risk"] == "SETTLED"
            return True

        filtered = [i for i in invoices if _ok(i) and (not q or q in i["id"].lower() or q in i["customer"].lower())]
        if sort_by == "Due Date Soonest": filtered.sort(key=lambda x: x["due_date"])
        elif sort_by == "Highest Amount": filtered.sort(key=lambda x: -x["amount"])
        elif sort_by == "Highest Balance": filtered.sort(key=lambda x: -x["outstanding_balance"])
        elif sort_by == "Collection Priority": filtered.sort(key=lambda x: -x["collection_priority"])
        else: filtered.sort(key=lambda x: (RISK_PRIORITY.get(x["risk"], 9), -x["score"], -x["outstanding_balance"]))

        if not filtered:
            st.warning("No invoices match your search and filter.")
            return

        st.dataframe(
            _invoice_df(filtered), width="stretch", hide_index=True,
            column_config={
                "Amount": st.column_config.NumberColumn(format=f"{cur}%.0f"),
                "Outstanding": st.column_config.NumberColumn(format=f"{cur}%.0f"),
                "Score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d/100"),
            },
        )
        st.markdown("---")
        id_options = [i["id"] for i in filtered]
        default_id = st.session_state.get("selected_invoice_id", id_options[0])
        if default_id not in id_options:
            default_id = id_options[0]
        chosen_id = st.selectbox(
            "Inspect Invoice", id_options, index=id_options.index(default_id),
            format_func=lambda iid: next(f"{x['id']} · {x['customer']} · {format_inr(x['outstanding_balance'], cur)} ({x['risk_tier']})" for x in invoices if x["id"] == iid),
        )
        st.session_state["selected_invoice_id"] = chosen_id
        inv = next(i for i in invoices if i["id"] == chosen_id)

        d1, d2 = st.columns([1.05, 1.0])
        with d1:
            st.markdown(
                f"""
                <div class="fs-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.7rem;">
                        <h3 style="margin:0;">{esc(inv['id'])} — {esc(inv['customer'])}</h3>
                        {render_badge_html(inv['risk'])}
                    </div>
                    <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.65rem;font-size:0.86rem;">
                        <div><span style="opacity:0.65;font-size:0.72rem;">RISK SCORE</span><br><b style="font-size:1.35rem;">{inv['score']} / 100</b></div>
                        <div><span style="opacity:0.65;font-size:0.72rem;">DUE STATUS</span><br><b>{esc(inv['due_status'])}</b></div>
                        <div><span style="opacity:0.65;font-size:0.72rem;">AMOUNT</span><br><b>{esc(format_inr(inv['amount'], cur))}</b></div>
                        <div><span style="opacity:0.65;font-size:0.72rem;">OUTSTANDING</span><br><b>{esc(format_inr(inv['outstanding_balance'], cur))}</b></div>
                        <div><span style="opacity:0.65;font-size:0.72rem;">DUE DATE</span><br><b>{esc(format_date_display(inv['due_date']))}</b></div>
                        <div><span style="opacity:0.65;font-size:0.72rem;">PROMISE STATUS</span><br><b>{esc(inv['promise_status'])}</b></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            factor_rows = [f for f in inv.get("factors", []) if f.get("max_points", 0) > 0]
            if factor_rows:
                fig_f = go.Figure()
                fig_f.add_trace(go.Bar(y=[f["factor"] for f in factor_rows], x=[f["max_points"] for f in factor_rows], orientation="h", name="Max", marker_color="rgba(100,116,139,0.28)"))
                fig_f.add_trace(go.Bar(y=[f["factor"] for f in factor_rows], x=[f["points"] for f in factor_rows], orientation="h", name="Points", marker_color=["#ef4444" if f["points"] >= 25 else "#f59e0b" if f["points"] > 0 else "#10b981" for f in factor_rows]))
                fig_f.update_layout(barmode="overlay", yaxis=dict(autorange="reversed"))
                style_plotly(fig_f, theme_mode=theme, height=200, title="Factor Point Breakdown")
                st.plotly_chart(fig_f, width="stretch")

        with d2:
            st.markdown("#### Why was it flagged?")
            for r in inv["reasons"]:
                st.markdown(f"• {r}")
            st.info(f"**Suggested Action:** {inv['action']}")
            tone = st.radio("Reminder Template", ["polite", "overdue", "promise"], horizontal=True, format_func=lambda t: t.title())
            st.code(generate_reminder_message(inv, tone=tone), language=None)
            bc1, bc2, bc3 = st.columns(3)
            bc1.download_button(
                "📄 Invoice PDF",
                data=build_invoice_risk_pdf(inv, db.list_payments(inv["id"]), db.list_promises(inv["id"]), company_name=state["company_name"]),
                file_name=f"finsight-invoice-{inv['id']}.pdf", mime="application/pdf", width="stretch",
            )
            if bc2.button("🎛️ Simulate", width="stretch"):
                _go_to("What-If Simulator", inv["id"]); st.rerun()
            if bc3.button("🗑️ Delete", width="stretch"):
                st.session_state["confirm_delete_inv"] = inv["id"]
            if st.session_state.get("confirm_delete_inv") == inv["id"]:
                st.warning(f"Permanently delete **{inv['id']}**?")
                cc1, cc2 = st.columns(2)
                if cc1.button("Confirm Delete", type="primary"):
                    db.delete_invoice(inv["id"])
                    db.log_activity("Deleted invoice", f"Removed {inv['id']}", category="INVOICE", entity_id=inv["id"])
                    st.session_state.pop("confirm_delete_inv", None)
                    st.rerun()
                if cc2.button("Cancel"):
                    st.session_state.pop("confirm_delete_inv", None); st.rerun()

    with tab_add:
        with st.form("add_invoice_form", clear_on_submit=True):
            c1, c2 = st.columns(2)
            new_id = c1.text_input("Invoice ID *", placeholder="INV-201")
            new_cust = c2.text_input("Customer Name *", placeholder="Acme Corp")
            new_amt = c1.number_input(f"Amount ({cur}) *", min_value=1.0, value=25000.0, step=500.0)
            new_bal = c2.number_input(f"Outstanding Balance ({cur}) *", min_value=0.0, value=25000.0, step=500.0)
            new_due = c1.date_input("Due Date *", value=date.today())
            new_inv_d = c2.date_input("Invoice Date", value=date.today())
            new_delay = c1.number_input("Avg Past Delay Days", min_value=0.0, value=0.0, step=1.0)
            new_usual = c2.number_input(f"Usual Order Size ({cur})", min_value=0.0, value=25000.0, step=500.0)
            if st.form_submit_button("Save Live Invoice", type="primary"):
                if not new_id.strip() or not new_cust.strip():
                    st.error("Invoice ID and Customer Name are required.")
                elif new_bal > new_amt:
                    st.error("Balance cannot exceed Invoice Amount.")
                elif new_id.strip().lower() in db.invoice_ids_lower():
                    st.error("Duplicate Invoice ID prevented.")
                else:
                    db.upsert_invoice({
                        "id": new_id.strip(), "customer": new_cust.strip(), "amount": new_amt,
                        "outstanding_balance": new_bal, "due_date": new_due.isoformat(),
                        "invoice_date": new_inv_d.isoformat(), "avg_past_delay_days": new_delay,
                        "usual_order_size": new_usual if new_usual > 0 else None,
                        "source": "manual", "is_demo": 0,
                    })
                    db.log_activity("Created live invoice", f"Added {new_id.strip()} ({new_cust.strip()})", category="INVOICE", entity_id=new_id.strip())
                    st.success(f"Invoice {new_id.strip()} saved as a LIVE record!")
                    st.rerun()


# ---------------- Page 4: What-If Risk Simulator (Strictly Read-Only) ----------------

def page_what_if_simulator(db: FinSightDatabase, state: dict[str, Any]) -> None:
    invoices = state["invoices"]
    cur = state["currency"]
    theme = state["theme_mode"]

    _render_topbar(
        "What-If Risk Simulator",
        "Test hypothetical payments, delays, and due-date extensions — actual database records are NEVER modified.",
        [("READ-ONLY SANDBOX", "fs-pill-ml")],
    )
    if not invoices:
        st.info("No invoices available to simulate.")
        return

    open_or_all = [i["id"] for i in invoices]
    default_id = st.session_state.get("selected_invoice_id", open_or_all[0])
    if default_id not in open_or_all:
        default_id = open_or_all[0]
    chosen_id = st.selectbox(
        "Select Invoice to Simulate", open_or_all, index=open_or_all.index(default_id),
        format_func=lambda iid: next(f"{x['id']} · {x['customer']} · {format_inr(x['outstanding_balance'], cur)} · Score {x['score']}" for x in invoices if x["id"] == iid),
    )
    inv = next(i for i in invoices if i["id"] == chosen_id)
    max_bal = float(inv["outstanding_balance"])

    s1, s2 = st.columns([1.0, 1.35])
    with s1:
        st.markdown('<div class="fs-card"><h3>Simulation Controls</h3><p>Adjust sliders to see immediate risk impact. Nothing is saved.</p></div>', unsafe_allow_html=True)
        sim_pay = st.slider(
            f"Simulated Partial Payment ({cur})",
            min_value=0.0, max_value=max(1.0, max_bal), value=0.0, step=max(100.0, round(max_bal / 40, -2)) if max_bal >= 100 else 1.0,
            disabled=max_bal <= 0,
        )
        sim_due_shift = st.slider("Shift Due Date (days: −earlier / +extended)", min_value=-30, max_value=45, value=0, step=1)
        base_delay = float(inv["avg_past_delay_days"] or 0.0)
        sim_delay = st.slider("Simulated Avg Past Delay (days)", min_value=0.0, max_value=30.0, value=min(30.0, base_delay), step=1.0)
        use_promise = st.checkbox("Add a simulated Promise-to-Pay date?")
        sim_promise = st.date_input("Simulated Promise Date", value=date.today()).isoformat() if use_promise else ""

    sim = simulate_invoice_risk(
        inv,
        simulated_payment=sim_pay if max_bal > 0 else 0.0,
        simulated_due_shift_days=sim_due_shift,
        simulated_avg_delay=sim_delay,
        simulated_promise_date=sim_promise,
        high_threshold=state["high_threshold"],
        watch_threshold=state["watch_threshold"],
    )
    b, sim_r = sim["baseline"], sim["simulated"]

    with s2:
        delta_sign = "+" if sim["score_delta"] > 0 else ""
        st.markdown(
            render_kpi_grid_html([
                ("Baseline Score", f"{b['score']} / 100", b["risk_tier"], "c-amber" if b["risk"] == "WATCH" else ("c-red" if b["risk"] == "HIGH" else "c-green"), "📌"),
                ("Simulated Score", f"{sim_r['score']} / 100", f"{delta_sign}{sim['score_delta']} pts ({sim_r['risk_tier']})", "c-green" if sim["score_delta"] < 0 else ("c-red" if sim["score_delta"] > 0 else "c-blue"), "🎯"),
                ("Simulated Balance", format_inr(sim_r["balance"], cur), f"Was {format_inr(b['balance'], cur)}", "c-cyan", "💰"),
                ("Tier Change", "YES" if sim["tier_changed"] else "No", f"{b['risk_tier']} → {sim_r['risk_tier']}", "c-green" if sim["tier_changed"] and sim["score_delta"] <= 0 else "c-blue", "🔄"),
            ], cols=4),
            unsafe_allow_html=True,
        )

        # Comparison bar chart
        b_fac = {f["factor"]: f["points"] for f in b["factors"] if f.get("max_points", 0) > 0}
        s_fac = {f["factor"]: f["points"] for f in sim_r["factors"] if f.get("max_points", 0) > 0}
        factors = list(b_fac.keys())
        fig_cmp = go.Figure()
        fig_cmp.add_trace(go.Bar(name="Baseline", x=factors, y=[b_fac[k] for k in factors], marker_color="#64748b"))
        fig_cmp.add_trace(go.Bar(name="Simulated", x=factors, y=[s_fac.get(k, 0) for k in factors], marker_color="#22d3ee"))
        fig_cmp.update_layout(barmode="group")
        style_plotly(fig_cmp, theme_mode=theme, height=265, title="Before vs After Risk Factor Comparison")
        st.plotly_chart(fig_cmp, width="stretch")

        st.markdown(f"**Simulated Due Status:** {esc(sim_r['due_status'])} &nbsp;|&nbsp; **Promise:** {esc(sim_r['promise_status'])}")
        st.info(f"**Simulated Recommended Action:** {sim_r['action']}")


# ---------------- Page 5: AI Risk Analytics (Forecast + Heatmap + Explainable AI) ----------------

def page_ai_analytics(db: FinSightDatabase, state: dict[str, Any]) -> None:
    invoices = state["invoices"]
    payments = state["payments"]
    cur = state["currency"]
    theme = state["theme_mode"]

    _render_topbar(
        "AI Risk Analytics & Intelligence",
        "Risk heatmap, cash flow forecasting, aging trends, and honest Explainable AI models.",
        [_mode_pill(state), ("ZERO FAKE PREDICTIONS", "fs-pill-ml")],
    )

    tab_heat, tab_fc, tab_ml = st.tabs([
        "🔥 Risk Heatmap & Trends",
        "💸 Cash Flow Forecasting",
        "🧠 ML Models & Explainable AI",
    ])

    with tab_heat:
        if not invoices:
            st.info("No invoice records available.")
        else:
            hm_df = build_risk_heatmap_matrix(invoices, max_customers=18)
            if not hm_df.empty:
                fig_hm = go.Figure(data=go.Heatmap(
                    z=hm_df.values,
                    x=hm_df.columns.tolist(),
                    y=hm_df.index.tolist(),
                    colorscale=[[0.0, "#0f5132"], [0.35, "#10b981"], [0.65, "#f59e0b"], [1.0, "#ef4444"]],
                    zmin=0, zmax=100,
                    text=hm_df.values,
                    texttemplate="%{text:.0f}",
                    colorbar=dict(title="Intensity"),
                ))
                fig_hm.update_layout(yaxis=dict(autorange="reversed"))
                style_plotly(fig_hm, theme_mode=theme, height=max(320, 28 * len(hm_df) + 80), title="Customer × Risk Dimension Heatmap (0–100 Normalized)")
                st.plotly_chart(fig_hm, width="stretch")

            c1, c2 = st.columns(2)
            with c1:
                fac_df = compute_risk_factor_frequency(invoices)
                if not fac_df.empty:
                    fig_f = px.bar(fac_df, x="Factor", y="Total Points Added", text="Triggered Count", color="Factor", color_discrete_sequence=["#ef4444", "#f59e0b", "#22d3ee"])
                    fig_f.update_traces(texttemplate="%{text} flagged", textposition="outside")
                    fig_f.update_layout(showlegend=False)
                    style_plotly(fig_f, theme_mode=theme, height=290, title="Risk Factor Impact")
                    st.plotly_chart(fig_f, width="stretch")
            with c2:
                df_i = pd.DataFrame(invoices)
                fig_h = px.histogram(df_i, x="score", nbins=12, color="risk", color_discrete_map={"HIGH": "#ef4444", "WATCH": "#f59e0b", "ON-TRACK": "#10b981", "SETTLED": "#3b82f6"})
                style_plotly(fig_h, theme_mode=theme, height=290, title="Risk Score Distribution")
                st.plotly_chart(fig_h, width="stretch")

    with tab_fc:
        if not invoices:
            st.info("No invoice records available to forecast.")
        else:
            st.markdown(
                '<div class="fs-card"><h3>Transparent Cash Flow Forecast</h3>'
                '<p><b>Actual Collected</b> values come strictly from logged payments. <b>Forecast</b> values are projections based on active Promise Dates or Due Dates + Avg Past Delay Days. Forecasts are estimates, not guaranteed receipts.</p></div>',
                unsafe_allow_html=True,
            )
            fc1, fc2 = st.columns(2)
            horizon = fc1.selectbox("Forecast Horizon", [30, 60, 90, 120], index=2, format_func=lambda d: f"Next {d} days")
            stress = fc2.slider("Stress Scenario: Extra Payment Delay (days)", min_value=0, max_value=30, value=0, step=5)
            fc = compute_cash_flow_forecast(invoices, payments, horizon_days=horizon, extra_delay_assumption=stress)

            st.markdown(
                render_kpi_grid_html([
                    ("Actual Collected", format_inr(fc["actual_collected_total"], cur), "Historical DB receipts", "c-green", "✅"),
                    ("Forecast: Promised", format_inr(fc["promised_in_horizon"], cur), f"Within {horizon}d horizon", "c-cyan", "📅"),
                    ("Forecast: Projected", format_inr(fc["projected_standard_in_horizon"], cur), "On-track / Watch", "c-blue", "📈"),
                    ("Forecast: At-Risk", format_inr(fc["high_risk_unpromised_in_horizon"], cur), "High-risk unpromised", "c-red", "⚠️"),
                ], cols=4),
                unsafe_allow_html=True,
            )

            tl_df = fc["timeline_df"]
            if not tl_df.empty:
                fig_fc = go.Figure()
                fig_fc.add_trace(go.Bar(x=tl_df["Month"], y=tl_df["Actual Collected"], name="Actual Collected", marker_color="#10b981"))
                fig_fc.add_trace(go.Bar(x=tl_df["Month"], y=tl_df["Forecast: Promised"], name="Forecast: Promised", marker_color="#22d3ee"))
                fig_fc.add_trace(go.Bar(x=tl_df["Month"], y=tl_df["Forecast: Projected"], name="Forecast: Projected", marker_color="#3b82f6"))
                fig_fc.add_trace(go.Bar(x=tl_df["Month"], y=tl_df["Forecast: At-Risk"], name="Forecast: At-Risk", marker_color="#ef4444"))
                fig_fc.update_layout(barmode="stack")
                style_plotly(fig_fc, theme_mode=theme, height=320, title=f"Actual vs Projected Cash Inflows ({horizon}-Day Horizon)")
                st.plotly_chart(fig_fc, width="stretch")

            if not fc["items_df"].empty:
                st.dataframe(fc["items_df"], width="stretch", hide_index=True)

    with tab_ml:
        st.markdown(
            '<div class="fs-card"><h3>Explainable AI &amp; Leakage-Free ML Lab</h3>'
            '<p>Uses <b>Permutation Importance</b> (holdout F1 drop), native feature importance, and per-invoice local contribution attribution (linear log-odds for Logistic Regression; training-median attribution for tree models). Optional <code>shap</code> library is not installed in this runtime, keeping Streamlit Cloud deployments fast and lightweight.</p></div>',
            unsafe_allow_html=True,
        )
        hist_rows = db.list_historical_outcomes()
        labeled_df = collect_labeled_training_data(state["raw_invoices"], hist_rows)
        elig = check_ml_eligibility(labeled_df)

        st.markdown(
            render_kpi_grid_html([
                ("Labeled Settled Rows", str(elig["n_samples"]), "Genuine historical outcomes", "c-cyan", "🗂️"),
                ("On-Time Outcomes", str(elig["class_counts"][0]), "Class 0", "c-green", "✅"),
                ("Late Outcomes", str(elig["class_counts"][1]), "Class 1", "c-red", "⏰"),
                ("ML Status", "Ready" if elig["eligible"] else "Needs Data", "Min 20 rows (5+ / class)", "c-green" if elig["eligible"] else "c-amber", "🧠"),
            ], cols=4),
            unsafe_allow_html=True,
        )
        if not elig["eligible"]:
            st.warning(f"**ML Classifier Not Trained Yet:** {elig['reason']}")
        else:
            mc1, mc2, mc3 = st.columns([1.4, 1.0, 1.0])
            algo = mc1.selectbox("Classifier Algorithm", ["Random Forest", "Logistic Regression", "Decision Tree"])
            test_pct = mc2.slider("Holdout Test %", min_value=20, max_value=40, value=25, step=5)
            mc3.write(""); mc3.write("")
            if mc3.button("🚀 Train & Evaluate", type="primary", width="stretch"):
                with st.spinner(f"Training {algo}..."):
                    bundle = train_and_evaluate_model(labeled_df, algorithm=algo, test_size=test_pct / 100.0)
                    st.session_state["trained_ml_bundle"] = bundle
                    db.log_activity("Trained ML model", f"{algo} (Accuracy {bundle['metrics']['accuracy']*100:.1f}%, F1 {bundle['metrics']['f1']*100:.1f}%).", category="ML")

            bundle = st.session_state.get("trained_ml_bundle")
            if bundle:
                met = bundle["metrics"]
                st.caption(f"Explainability method: **{bundle.get('explainability_method', 'Feature Importance')}**")
                st.markdown(
                    render_kpi_grid_html([
                        ("Accuracy", f"{met['accuracy']*100:.1f}%", f"Test n={bundle['n_test']}", "c-blue", "🎯"),
                        ("Precision", f"{met['precision']*100:.1f}%", "Late class", "c-green", "✓"),
                        ("Recall", f"{met['recall']*100:.1f}%", "Late class", "c-amber", "⚡"),
                        ("F1 / AUC", f"{met['f1']*100:.1f}%", f"AUC: {met['roc_auc']:.3f}" if met["roc_auc"] is not None else "AUC: N/A", "c-cyan", "📈"),
                    ], cols=4),
                    unsafe_allow_html=True,
                )
                g1, g2 = st.columns(2)
                with g1:
                    perm_items = bundle.get("permutation_importances") or []
                    if perm_items:
                        fig_perm = px.bar(pd.DataFrame(perm_items), x="mean_drop", y="label", orientation="h", labels={"mean_drop": "F1 Drop When Shuffled", "label": "Feature"})
                        fig_perm.update_layout(yaxis=dict(autorange="reversed"))
                        style_plotly(fig_perm, theme_mode=theme, height=270, title="Holdout Permutation Importance")
                        st.plotly_chart(fig_perm, width="stretch")
                with g2:
                    cm = bundle["confusion_matrix"]
                    fig_cm = go.Figure(data=go.Heatmap(z=cm, x=["Pred On-Time", "Pred Late"], y=["Actual On-Time", "Actual Late"], text=cm, texttemplate="%{text}", colorscale="Blues", showscale=False))
                    style_plotly(fig_cm, theme_mode=theme, height=270, title="Holdout Confusion Matrix")
                    st.plotly_chart(fig_cm, width="stretch")

                preds_df = predict_open_invoices(bundle, invoices)
                if not preds_df.empty:
                    st.dataframe(preds_df, width="stretch", hide_index=True)

        st.markdown("---")
        reg_elig = check_delay_regression_eligibility(labeled_df)
        if not reg_elig["eligible"]:
            st.info(f"**Payment Delay Days Regression Not Trained Yet:** {reg_elig['reason']}")
        else:
            rc1, rc2 = st.columns([1.6, 1.0])
            reg_algo = rc1.selectbox("Delay Regression Algorithm", ["Random Forest", "Ridge Regression", "Decision Tree"])
            rc2.write(""); rc2.write("")
            if rc2.button("📈 Train Delay Regressor", width="stretch"):
                st.session_state["trained_reg_bundle"] = train_and_evaluate_delay_regressor(labeled_df, algorithm=reg_algo)
            rb = st.session_state.get("trained_reg_bundle")
            if rb:
                rm = rb["metrics"]
                st.markdown(f"**MAE:** `{rm['mae']} days` · **RMSE:** `{rm['rmse']} days` · **R²:** `{rm['r2']}`")
                dp = predict_delay_days(rb, invoices)
                if not dp.empty:
                    st.dataframe(dp, width="stretch", hide_index=True)


# ---------------- Page 6: Customer 360° Profile ----------------

def page_customer_360(db: FinSightDatabase, state: dict[str, Any]) -> None:
    invoices = state["invoices"]
    cur = state["currency"]
    theme = state["theme_mode"]

    _render_topbar(
        "Customer 360° Profile",
        "Deep financial intelligence per customer: totals, aging, partial payments, trends, promises, and insights.",
        [_mode_pill(state), (f"{len({i['customer'] for i in invoices})} CUSTOMERS", "")],
    )
    if not invoices:
        st.info("No customers in the current view. Switch Data Mode in the sidebar or import records in **Data Management**.")
        return

    cust_df = compute_customer_analytics(invoices)
    selected_cust = st.selectbox(
        "Select Customer",
        cust_df["Customer"].tolist(),
        format_func=lambda name: (
            f"{name} · {cust_df.loc[cust_df['Customer'] == name, 'Risk Tier'].iloc[0]} "
            f"({format_inr(cust_df.loc[cust_df['Customer'] == name, 'Outstanding Balance'].iloc[0], cur)} open)"
        ),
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
    prof = c360["profile"]

    # Identity & Contact Header Card
    email_txt = prof["contact_email"] or "Not recorded"
    phone_txt = prof["contact_phone"] or "Not recorded"
    notes_txt = prof["notes"] or "No account notes yet."
    delay_txt = "N/A" if c360["avg_past_delay_days"] is None else f"{c360['avg_past_delay_days']:.1f} days"
    st.markdown(
        f'<div class="fs-card">'
        f'<div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:0.7rem;">'
        f'<div><h3 style="font-size:1.18rem;margin:0;">{esc(selected_cust)}</h3>'
        f'<p style="margin-top:0.25rem;">📧 {esc(email_txt)} &nbsp;·&nbsp; 📞 {esc(phone_txt)} &nbsp;·&nbsp; '
        f'Avg Delay: <b>{esc(delay_txt)}</b></p>'
        f'<p style="margin-top:0.2rem;font-size:0.79rem;opacity:0.85;">📝 {esc(notes_txt)}</p></div>'
        f'<div style="text-align:right;">{render_badge_html(c360["risk_tier"])}'
        f'<div style="font-size:0.76rem;margin-top:0.35rem;opacity:0.8;">Avg Score: <b>{c360["avg_risk_score"]:.1f}/100</b> (Peak: {c360["max_risk_score"]})</div></div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    # 5-Card Executive KPI Row
    risk_color = "c-red" if c360["risk_tier"] == "High Risk" else ("c-amber" if c360["risk_tier"] == "Medium Risk" else "c-green")
    st.markdown(
        render_kpi_grid_html([
            ("Total Invoice Amount", format_inr(c360["total_billed"], cur), f"{c360['total_invoices']} total invoice(s)", "c-blue", "🧾"),
            ("Total Outstanding", format_inr(c360["total_outstanding"], cur), f"{c360['pending_count']} pending · {c360['partial_invoice_count']} partial", "c-red" if c360["overdue_count"] else "c-cyan", "💰"),
            ("Total Paid", format_inr(c360["total_paid"], cur), f"Collection rate: {c360['collection_rate_pct']:.1f}%", "c-green", "✅"),
            ("Overdue Invoices", str(c360["overdue_count"]), f"{format_inr(c360['overdue_amount'], cur)} overdue ({c360['overdue_share_pct']:.1f}%)", "c-red" if c360["overdue_count"] else "c-green", "⏰"),
            ("Risk Score (0–100)", f"{c360['avg_risk_score']:.0f} / 100", c360["risk_tier"], risk_color, "🛡️"),
        ], cols=5),
        unsafe_allow_html=True,
    )

    # Interactive Charts Row: Payment History & Trends + Customer Invoice Aging
    ch1, ch2 = st.columns([1.15, 1.0])
    with ch1:
        pt_df = c360["payment_trend_df"]
        if not pt_df.empty:
            fig_pt = go.Figure()
            fig_pt.add_trace(go.Bar(x=pt_df["Month"], y=pt_df["Invoice Due"], name="Invoice Due", marker_color="#3b82f6"))
            fig_pt.add_trace(go.Bar(x=pt_df["Month"], y=pt_df["Payments Received"], name="Payments Received (Logged)", marker_color="#10b981"))
            fig_pt.update_layout(barmode="group")
            style_plotly(fig_pt, theme_mode=theme, height=290, title="Customer Payment History & Monthly Trends")
            st.plotly_chart(fig_pt, width="stretch")
        else:
            st.info("No dated invoice or payment history available to chart yet.")
        if c360["receipts_df"].empty:
            st.caption("No logged receipts in the payments table yet — bars reflect invoice due amounts only.")

    with ch2:
        ag_df = c360["aging_df"]
        fig_ag = px.bar(
            ag_df,
            x="Aging Bucket",
            y="Outstanding Balance",
            text="Invoices",
            color="Aging Bucket",
            color_discrete_sequence=["#10b981", "#f59e0b", "#f97316", "#ef4444", "#991b1b"],
        )
        fig_ag.update_traces(texttemplate="%{text} inv", textposition="outside")
        fig_ag.update_layout(showlegend=False)
        style_plotly(fig_ag, theme_mode=theme, height=290, title="Customer Invoice Aging (0–30 / 31–60 / 61–90 / 90+)")
        st.plotly_chart(fig_ag, width="stretch")

    # Customer-Specific Financial Insights
    st.markdown('<div class="fs-section-title">💡 Customer-Specific Financial Insights</div>', unsafe_allow_html=True)
    ins_left, ins_right = st.columns([1.3, 1.0])
    with ins_left:
        sev_cls = {"high": "fs-alert", "warn": "fs-alert fs-alert-warn", "ok": "fs-alert fs-alert-ok", "info": "fs-alert fs-alert-info"}
        for item in c360["insights"]:
            cls = sev_cls.get(item["severity"], "fs-alert fs-alert-info")
            st.markdown(f'<div class="{cls}"><b>{esc(item["title"])}:</b> {esc(item["text"])}</div>', unsafe_allow_html=True)
    with ins_right:
        st.markdown(
            f'<div class="fs-card"><h3>Suggested Follow-Up Action</h3>'
            f'<p>{esc(c360["recommended_action"])}</p>'
            f'<p style="margin-top:0.55rem;font-size:0.78rem;"><b>Promises:</b> {c360["promise_summary"]["active"]} active · '
            f'{c360["promise_summary"]["broken"]} missed · {c360["promise_summary"]["settled"]} settled</p></div>',
            unsafe_allow_html=True,
        )
        if st.download_button(
            f"📄 Download {selected_cust} 360° PDF",
            data=build_customer_risk_pdf(selected_cust, c_invs, prof, c_pays, company_name=state["company_name"]),
            file_name=f"finsight-customer360-{selected_cust.replace(' ', '_').lower()}.pdf",
            mime="application/pdf",
            width="stretch",
            type="primary",
        ):
            db.log_activity("Generated Customer 360° PDF", f"Customer {selected_cust}", category="REPORT", entity_id=selected_cust)

    # Detailed Tabbed Sub-Ledgers
    t_all, t_pend, t_pay, t_prom = st.tabs([
        f"🧾 All Invoices ({c360['total_invoices']})",
        f"⏰ Pending & Overdue ({c360['pending_count']})",
        f"💳 Partial & Payment History ({len(c360['receipts_df'])})",
        f"📅 Promises & Contact ({c360['promise_summary']['total']})",
    ])

    with t_all:
        st.dataframe(
            _invoice_df(c_invs),
            width="stretch",
            hide_index=True,
            column_config={
                "Amount": st.column_config.NumberColumn(format=f"{cur}%.0f"),
                "Outstanding": st.column_config.NumberColumn(format=f"{cur}%.0f"),
                "Score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d/100"),
            },
        )

    with t_pend:
        if not c360["pending_invoices"]:
            st.success("No pending or overdue invoices — this customer is fully settled!")
        else:
            if c360["overdue_invoices"]:
                st.markdown(f"**Overdue Invoices ({c360['overdue_count']}):**")
                st.dataframe(_invoice_df(c360["overdue_invoices"]), width="stretch", hide_index=True)
            st.markdown(f"**All Pending Open Invoices ({c360['pending_count']}):**")
            st.dataframe(_invoice_df(c360["pending_invoices"]), width="stretch", hide_index=True)

    with t_pay:
        if c360["partial_invoices"]:
            st.markdown(f"**Invoices with Partial Payment Applied ({c360['partial_invoice_count']}):**")
            st.dataframe(
                pd.DataFrame([
                    {
                        "Invoice ID": i["id"],
                        "Amount": i["amount"],
                        "Paid Amount": i["paid_amount"],
                        "Remaining": i["outstanding_balance"],
                        "Paid %": round(float(i["paid_amount"]) / float(i["amount"]) * 100.0, 1) if float(i["amount"]) > 0 else 0.0,
                        "Risk Tag": i["risk"],
                    }
                    for i in c360["partial_invoices"]
                ]),
                width="stretch",
                hide_index=True,
            )
        if not c360["receipts_df"].empty:
            st.markdown(f"**Logged Payment Receipts ({len(c360['receipts_df'])} — Total: {format_inr(c360['logged_payments_total'], cur)}):**")
            st.dataframe(c360["receipts_df"], width="stretch", hide_index=True)
            items_html = "".join(
                f'<div class="fs-tl-item"><span class="fs-tl-dot"></span>'
                f'<div class="fs-tl-title">{esc(format_inr(p["amount"], cur))} via {esc(p["mode"])} ({esc(p["invoice_id"])})</div>'
                f'<div class="fs-tl-meta">{esc(format_date_display(p["payment_date"]))} · Ref: {esc(p.get("reference") or "—")}</div></div>'
                for p in c_pays
            )
            st.markdown(f'<div class="fs-card"><div class="fs-timeline">{items_html}</div></div>', unsafe_allow_html=True)
        else:
            st.info("No individual payment receipts logged for this customer yet.")

    with t_prom:
        p1, p2 = st.columns([1.0, 1.15])
        with p1:
            with st.form("cust360_form"):
                st.markdown(f"**Edit Contact & Notes — {selected_cust}**")
                email = st.text_input("Email", value=prof["contact_email"])
                phone = st.text_input("Phone", value=prof["contact_phone"])
                notes = st.text_area("Account Notes", value=prof["notes"], height=85)
                if st.form_submit_button("Save Profile", type="primary"):
                    db.update_customer_profile(selected_cust, email=email, phone=phone, notes=notes)
                    db.log_activity("Updated customer profile", f"Saved contact details for {selected_cust}", category="CUSTOMER", entity_id=selected_cust)
                    st.success("Profile saved!"); st.rerun()
        with p2:
            st.markdown("**Promise-to-Pay History**")
            if c_proms:
                st.dataframe(pd.DataFrame(c_proms)[["invoice_id", "promise_date", "status", "note", "created_at"]], width="stretch", hide_index=True)
            else:
                st.caption("No promise-to-pay dates recorded for this customer yet.")
            fig_sc = px.scatter(
                cust_df, x="Avg Risk Score", y="Outstanding Balance", size="Total Billed",
                color="Risk Tier", hover_name="Customer",
                color_discrete_map={"High Risk": "#ef4444", "Medium Risk": "#f59e0b", "Low Risk": "#10b981", "Settled": "#3b82f6"},
            )
            style_plotly(fig_sc, theme_mode=theme, height=250, title="Portfolio Position (Risk vs Exposure)")
            st.plotly_chart(fig_sc, width="stretch")


# ---------------- Page 7: Payment Tracking & Collection Priority Engine ----------------

def page_payment_tracking(db: FinSightDatabase, state: dict[str, Any]) -> None:
    invoices = state["invoices"]
    cur = state["currency"]
    s = state["summary"]
    open_invs = [i for i in invoices if i["outstanding_balance"] > 0]

    _render_topbar(
        "Payment Tracking & Collection Engine",
        "Record partial/full payments, promise-to-pay dates, and follow the explained Collection Priority Engine.",
        [_mode_pill(state), (f"{len(open_invs)} OPEN", "")],
    )

    st.markdown(
        render_kpi_grid_html([
            ("Payments Received", format_inr(s["total_received"], cur), f"{len(state['payments'])} receipt(s)", "c-green", "💚"),
            ("Remaining Balance", format_inr(s["total_outstanding"], cur), f"{s['open_invoices']} open invoice(s)", "c-blue", "💼"),
            ("Active Promises", str(s["promised_count"]), f"{len(state['alerts']['broken_promises'])} missed", "c-amber", "📅"),
            ("Overdue Balance", format_inr(s["overdue_exposure"], cur), f"{s['overdue_count']} overdue", "c-red", "🚨"),
        ], cols=4),
        unsafe_allow_html=True,
    )

    if open_invs:
        open_ids = [i["id"] for i in open_invs]
        default_id = st.session_state.get("selected_invoice_id", open_ids[0])
        if default_id not in open_ids:
            default_id = open_ids[0]
        selected_id = st.selectbox(
            "Select Open Invoice", open_ids, index=open_ids.index(default_id),
            format_func=lambda iid: next(f"{x['id']} · {x['customer']} · {format_inr(x['outstanding_balance'], cur)} ({x['risk_tier']})" for x in open_invs if x["id"] == iid),
        )
        inv = next(i for i in open_invs if i["id"] == selected_id)
        st.session_state["selected_invoice_id"] = selected_id

        cp1, cp2 = st.columns(2)
        with cp1:
            with st.form("promise_form"):
                st.markdown(f"**📅 Promise-to-Pay ({inv['id']})**")
                prom_date = st.date_input("Expected Payment Date", value=date.fromisoformat(inv["promise_date"]) if inv["promise_date"] else date.today())
                prom_note = st.text_input("Follow-up Note", placeholder="Confirmed by customer")
                if st.form_submit_button("Save Promise Date", type="primary", width="stretch"):
                    db.save_promise(inv["id"], prom_date.isoformat(), note=prom_note)
                    st.success(f"Promise date saved for {inv['id']}!"); st.rerun()
        with cp2:
            st.markdown(f"**💰 Record Payment ({inv['id']})**")
            max_bal = float(inv["outstanding_balance"])
            pay_amt = st.number_input(f"Payment ({cur})", min_value=0.0, max_value=max_bal, value=min(10000.0, max_bal), step=500.0)
            cm, cd = st.columns(2)
            pay_mode = cm.selectbox("Mode", PAYMENT_MODES)
            pay_date = cd.date_input("Date", value=date.today())
            pay_ref = st.text_input("Reference / UTR")
            if st.button("Save Payment Update", type="primary", width="stretch"):
                if pay_amt <= 0:
                    st.error("Enter a payment greater than 0.")
                else:
                    updated = db.record_payment(inv["id"], pay_amt, pay_mode, pay_date.isoformat(), reference=pay_ref)
                    st.success(f"Saved {format_inr(pay_amt, cur)}. Remaining: {format_inr(updated['outstanding_balance'], cur)}.")
                    st.rerun()

    st.markdown("---")
    t_q, t_tl, t_pr = st.tabs(["🎯 Collection Priority Engine", "🕒 Payment History Timeline", "📌 Promise History"])
    with t_q:
        pq_df = build_explained_priority_queue(invoices)
        if not pq_df.empty:
            st.dataframe(pq_df, width="stretch", hide_index=True)
        else:
            st.success("All invoices are settled!")
    with t_tl:
        if state["payments"]:
            items_html = "".join(
                f'<div class="fs-tl-item"><span class="fs-tl-dot"></span>'
                f'<div class="fs-tl-title">{esc(format_inr(p["amount"], cur))} · {esc(p["invoice_id"])} ({esc(p["mode"])})</div>'
                f'<div class="fs-tl-meta">{esc(format_date_display(p["payment_date"]))} · Ref: {esc(p.get("reference") or "—")} · {esc(p["created_at"])}</div></div>'
                for p in state["payments"]
            )
            st.markdown(f'<div class="fs-card"><div class="fs-timeline">{items_html}</div></div>', unsafe_allow_html=True)
        else:
            st.caption("No payments logged yet.")
    with t_pr:
        if state["promises"]:
            st.dataframe(pd.DataFrame(state["promises"])[["invoice_id", "customer", "promise_date", "status", "note", "created_at"]], width="stretch", hide_index=True)
        else:
            st.caption("No promises logged yet.")


# ---------------- Page 8: Reports & Downloads ----------------

def page_reports(db: FinSightDatabase, state: dict[str, Any]) -> None:
    invoices = state["invoices"]
    payments = state["payments"]
    company = state["company_name"]

    _render_topbar("Reports & Downloads", "4 branded PDF reports and processed CSV exports.", [_mode_pill(state)])
    if not invoices:
        st.info("No invoices available for reporting.")
        return
    cust_df = compute_customer_analytics(invoices)
    monthly_df = compute_monthly_trends(invoices, payments)

    r1, r2 = st.columns(2)
    with r1:
        st.markdown('<div class="fs-card"><h3>1. Invoice Risk Report</h3><p>Score, factor chart, payment &amp; promise history.</p></div>', unsafe_allow_html=True)
        ic = st.selectbox("Invoice", [i["id"] for i in invoices], key="rep_inv")
        io_obj = next(i for i in invoices if i["id"] == ic)
        if st.download_button("⬇️ Download Invoice PDF", data=build_invoice_risk_pdf(io_obj, db.list_payments(ic), db.list_promises(ic), company_name=company), file_name=f"finsight-invoice-{ic}.pdf", mime="application/pdf", width="stretch", type="primary"):
            db.log_activity("Generated Invoice PDF", f"Invoice {ic}", category="REPORT", entity_id=ic)
    with r2:
        st.markdown('<div class="fs-card"><h3>2. Customer Risk Report</h3><p>Profile, exposure charts, ledger &amp; follow-up plan.</p></div>', unsafe_allow_html=True)
        cc = st.selectbox("Customer", cust_df["Customer"].tolist(), key="rep_cust")
        c_invs = [i for i in invoices if i["customer"] == cc]
        c_prof = next((p for p in db.list_customers() if p["name"] == cc), {})
        c_pays = [p for p in payments if p["invoice_id"] in {i["id"] for i in c_invs}]
        if st.download_button("⬇️ Download Customer PDF", data=build_customer_risk_pdf(cc, c_invs, c_prof, c_pays, company_name=company), file_name=f"finsight-customer-{cc.replace(' ', '_').lower()}.pdf", mime="application/pdf", width="stretch", type="primary"):
            db.log_activity("Generated Customer PDF", f"Customer {cc}", category="REPORT", entity_id=cc)

    r3, r4 = st.columns(2)
    with r3:
        st.markdown('<div class="fs-card"><h3>3. Business Risk Summary</h3><p>Portfolio KPIs, risk distribution &amp; priority queue.</p></div>', unsafe_allow_html=True)
        if st.download_button("⬇️ Download Business PDF", data=build_business_risk_pdf(state["summary"], invoices, cust_df, company_name=company), file_name=f"finsight-business-risk-{date.today().isoformat()}.pdf", mime="application/pdf", width="stretch", type="primary"):
            db.log_activity("Generated Business Risk PDF", f"{len(invoices)} invoices", category="REPORT")
    with r4:
        st.markdown('<div class="fs-card"><h3>4. Monthly Financial Report</h3><p>Monthly dues, logged receipts &amp; cash-flow trend.</p></div>', unsafe_allow_html=True)
        months = sorted({str(i["due_date"])[:7] for i in invoices if i.get("due_date")} | {str(p["payment_date"])[:7] for p in payments if p.get("payment_date")}) or [date.today().strftime("%Y-%m")]
        mc = st.selectbox("Month", months, key="rep_month")
        if st.download_button("⬇️ Download Monthly PDF", data=build_monthly_summary_pdf(mc, invoices, payments, monthly_df, company_name=company), file_name=f"finsight-monthly-{mc}.pdf", mime="application/pdf", width="stretch", type="primary"):
            db.log_activity("Generated Monthly PDF", f"Month {mc}", category="REPORT", entity_id=mc)


# ---------------- Page 9: Data Management (CSV + Data Quality + Audit Log + Backup) ----------------

def page_data_management(db: FinSightDatabase, state: dict[str, Any]) -> None:
    invoices = state["invoices"]

    _render_topbar(
        "Data Management, Quality & Audit",
        "CSV import with preview, Data Quality Monitor, Historical ML datasets, Activity Audit Log, and JSON backups.",
        [_mode_pill(state)],
    )

    t_csv, t_dq, t_aud, t_hist, t_bak = st.tabs([
        "📥 CSV Import",
        "🩺 Data Quality Monitor",
        "📜 Activity & Audit Log",
        "🧠 Historical ML Data",
        "💾 Backup & Restore",
    ])

    with t_csv:
        uc1, uc2 = st.columns([2.1, 1.0])
        uploaded = uc1.file_uploader("Upload live invoice CSV (tagged is_demo=0)", type=["csv"], key="dm_csv_upload")
        uc2.download_button("⬇️ Sample CSV", data=generate_sample_csv_bytes(), file_name="finsight-sample-invoices.csv", mime="text/csv", width="stretch")
        if uc2.download_button("⬇️ Export Active CSV", data=export_invoices_csv_bytes(invoices), file_name="finsight-owner-summary-updated.csv", mime="text/csv", width="stretch", disabled=not invoices):
            db.log_activity("Exported CSV", f"Exported {len(invoices)} active invoice(s).", category="EXPORT")
        if uc2.button("🧪 Test Invalid CSV", width="stretch"):
            st.error("Simulated validation error — missing required columns: " + ", ".join(REQUIRED_COLUMNS))

        if uploaded is not None:
            try:
                res = parse_and_validate_invoices_csv(uploaded.getvalue(), filename=uploaded.name, existing_ids_lower=db.invoice_ids_lower())
                st.success(f"Validated **{res['total_rows']}** row(s).")
                if res["duplicate_in_db"]:
                    st.warning(f"Duplicate IDs already in DB: {', '.join(res['duplicate_in_db'][:10])}")
                st.dataframe(pd.DataFrame(res["records"]).head(25), width="stretch", hide_index=True)
                mode = st.radio("Duplicate handling", ["Skip existing duplicates", "Update existing records"], horizontal=True)
                if st.button("🚀 Confirm & Import as Live Records", type="primary"):
                    for r in res["records"]:
                        r["is_demo"] = 0
                    stats = db.bulk_upsert_invoices(res["records"], mode="skip" if mode.startswith("Skip") else "update", log_action=f"CSV imported: {uploaded.name}")
                    db.log_activity("Imported CSV", f"{uploaded.name}: +{stats['inserted']} inserted, {stats['updated']} updated, {stats['skipped']} skipped.", category="IMPORT")
                    st.success(f"Imported! Inserted: {stats['inserted']} · Updated: {stats['updated']} · Skipped: {stats['skipped']}.")
                    st.rerun()
            except CSVValidationError as exc:
                st.error(str(exc))
                for err in exc.row_errors:
                    st.caption(f"• {err}")

    with t_dq:
        dq = run_data_quality_audit(state["raw_invoices"], state["payments"], state["promises"])
        st.markdown(
            render_kpi_grid_html([
                ("Data Health Score", f"{dq['health_score']} / 100", f"{dq['total_records_checked']} record(s) scanned", "c-green" if dq["health_score"] >= 85 else ("c-amber" if dq["health_score"] >= 60 else "c-red"), "🩺"),
                ("Critical Issues", str(dq["critical_count"]), "Duplicates / bad amounts", "c-red" if dq["critical_count"] else "c-green", "🚨"),
                ("Warnings", str(dq["warning_count"]), "Dates / outliers", "c-amber" if dq["warning_count"] else "c-green", "⚠️"),
                ("Info Notices", str(dq["info_count"]), "Missing optional fields", "c-cyan", "ℹ️"),
            ], cols=4),
            unsafe_allow_html=True,
        )
        if dq["issues_df"].empty:
            st.success("Zero data-quality issues detected across all active records!")
        else:
            st.dataframe(dq["issues_df"], width="stretch", hide_index=True)

    with t_aud:
        ac1, ac2 = st.columns([1.2, 0.8])
        cat_filter = ac1.selectbox("Filter Category", ["ALL", "GENERAL", "INVOICE", "PAYMENT", "PROMISE", "IMPORT", "EXPORT", "REPORT", "CUSTOMER", "ML", "SETTINGS"])
        acts = db.list_activity(limit=200, category=cat_filter)
        if acts:
            aud_df = pd.DataFrame(acts)
            ac2.write(""); ac2.write("")
            ac2.download_button("⬇️ Export Audit Log CSV", data=aud_df.to_csv(index=False).encode("utf-8-sig"), file_name=f"finsight-audit-log-{date.today().isoformat()}.csv", mime="text/csv", width="stretch")
            st.dataframe(aud_df[["created_at", "category", "action", "entity_id", "details"]], width="stretch", hide_index=True)
        else:
            st.info("No audit entries match the selected category.")

    with t_hist:
        hist_rows = db.list_historical_outcomes()
        st.caption(f"Stored real historical ML records: **{len(hist_rows)}**")
        hc1, hc2 = st.columns([2, 1])
        hf = hc1.file_uploader("Upload historical settled CSV", type=["csv"], key="dm_hist_upload")
        hc2.download_button("⬇️ Template CSV", data=generate_historical_template_csv_bytes(), file_name="finsight-historical-template.csv", mime="text/csv", width="stretch")
        if hist_rows and hc2.button("🗑️ Clear Historical Data", width="stretch"):
            db.clear_historical_outcomes()
            st.session_state.pop("trained_ml_bundle", None)
            st.session_state.pop("trained_reg_bundle", None)
            st.rerun()
        if hf is not None:
            try:
                parsed = parse_historical_outcomes_csv(hf.getvalue(), filename=hf.name)
                st.dataframe(pd.DataFrame(parsed).head(20), width="stretch", hide_index=True)
                if st.button("Import Historical Outcomes", type="primary"):
                    db.save_historical_outcomes(parsed, dataset_name=hf.name)
                    st.success(f"Imported {len(parsed)} records!"); st.rerun()
            except CSVValidationError as exc:
                st.error(str(exc))

    with t_bak:
        b1, b2 = st.columns(2)
        b1.download_button("💾 Download JSON Backup", data=db.export_backup_json().encode("utf-8"), file_name=f"finsight-backup-{date.today().isoformat()}.json", mime="application/json", width="stretch", type="primary")
        sq = db.read_sqlite_bytes()
        b2.download_button("🗄️ Download SQLite DB", data=sq or b"", file_name="finsight_risktag.db", mime="application/octet-stream", disabled=sq is None, width="stretch")
        rf = st.file_uploader("Restore JSON Backup", type=["json"], key="dm_restore_json")
        if rf is not None:
            ok = st.checkbox("Replace current workspace with backup contents.")
            if st.button("♻️ Restore Now", disabled=not ok, type="primary"):
                try:
                    cnt = db.restore_backup_json(rf.getvalue().decode("utf-8"))
                    st.success(f"Restored {cnt['invoices']} invoices, {cnt['payments']} payments, {cnt['promises']} promises!")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))


# ---------------- Page 10: Settings ----------------

def page_settings(db: FinSightDatabase, state: dict[str, Any]) -> None:
    status = backend_status()
    sc = state["scope_counts"]
    _render_topbar("Settings & Workspace Control", "Theme, Demo vs Live isolation, risk thresholds, DB status, and About.", [(f"v{APP_VERSION}", "")])

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**🎨 Theme Mode**")
        chosen_t = st.radio("Theme", ["dark", "light"], index=0 if state["theme_mode"] == "dark" else 1, horizontal=True, format_func=lambda m: "🌙 Dark Navy" if m == "dark" else "☀️ Light Mode")
        if chosen_t != state["theme_mode"]:
            db.update_setting("theme_mode", chosen_t); st.rerun()
    with c2:
        st.markdown("**🧪 Demo vs Live Workspace Isolation**")
        wm = st.radio(
            "Active Records Scope", ["all", "demo", "live"],
            index=["all", "demo", "live"].index(state["workspace_mode"]),
            horizontal=True,
            format_func=lambda m: {"all": f"All ({sc['live']+sc['demo']})", "demo": f"Demo Only ({sc['demo']})", "live": f"Live Only ({sc['live']})"}[m],
        )
        if wm != state["workspace_mode"]:
            db.update_setting("workspace_mode", wm)
            db.log_activity("Switched workspace mode", f"Set scope to {wm.upper()}", category="SETTINGS")
            st.rerun()

    with st.form("settings_form"):
        a, b = st.columns(2)
        comp = a.text_input("Organization Name", value=state["company_name"])
        curr = b.selectbox("Currency", ["₹", "$", "€", "£"], index=["₹", "$", "€", "£"].index(state["currency"]) if state["currency"] in ["₹", "$", "€", "£"] else 0)
        hi = a.slider("High Risk Threshold", 40, 90, state["high_threshold"])
        wa = b.slider("Watch Threshold", 5, 50, state["watch_threshold"])
        rm = st.slider("Reminder Window (days)", 1, 30, state["reminder_window_days"])
        if st.form_submit_button("Save Preferences", type="primary"):
            if wa >= hi:
                st.error("Watch threshold must be below High Risk threshold.")
            else:
                db.update_setting("company_name", comp.strip() or APP_NAME)
                db.update_setting("currency_symbol", curr)
                db.update_setting("high_risk_threshold", str(hi))
                db.update_setting("watch_risk_threshold", str(wa))
                db.update_setting("reminder_window_days", str(rm))
                db.log_activity("Updated settings", f"High≥{hi}, Watch≥{wa}, Window={rm}d", category="SETTINGS")
                st.success("Saved!"); st.rerun()

    st.markdown(f'<div class="fs-card"><h3>Database Status</h3><p>Backend: <code>{esc(status["backend"])}</code> · Location: <code>{esc(status["db_path"])}</code><br>{esc(status["persistent_note"])}</p></div>', unsafe_allow_html=True)
    if st.button("🔄 Reset Demo (Restore 19 Sample Invoices)", width="stretch"):
        db.reset_to_demo()
        st.session_state.pop("trained_ml_bundle", None)
        st.session_state.pop("trained_reg_bundle", None)
        st.success("Demo reset complete!"); st.rerun()


# ---------------- Main App Shell ----------------

def main() -> None:
    db = get_database()
    state = load_app_state(db)
    st.markdown(build_css(state["theme_mode"]), unsafe_allow_html=True)

    if "nav_page" not in st.session_state or st.session_state["nav_page"] not in NAV_PAGES:
        st.session_state["nav_page"] = "Executive Summary"

    with st.sidebar:
        st.markdown(
            f'<div class="fs-brand"><div class="fs-logo-mark">FR</div><div><div class="fs-brand-name">FinSight</div><div class="fs-brand-tag">RISKTAG · v{esc(APP_VERSION)}</div></div></div>',
            unsafe_allow_html=True,
        )
        idx = NAV_PAGES.index(st.session_state["nav_page"])
        selected = st.radio("Navigation", NAV_PAGES, index=idx, format_func=lambda p: f"{NAV_ICONS[p]}  {p}", label_visibility="collapsed")
        st.session_state["nav_page"] = selected

        # Interactive Demo / Live quick switch (never mixes data)
        sc = state["scope_counts"]
        mode_map = {"all": f"All ({sc['live']+sc['demo']})", "demo": f"Demo ({sc['demo']})", "live": f"Live ({sc['live']})"}
        new_mode = st.selectbox("Data Mode", ["all", "demo", "live"], index=["all", "demo", "live"].index(state["workspace_mode"]), format_func=lambda m: mode_map[m])
        if new_mode != state["workspace_mode"]:
            db.update_setting("workspace_mode", new_mode)
            st.rerun()

        s = state["summary"]
        st.markdown(
            f'<div class="fs-side-stat"><div><b>{s["total_invoices"]}</b> shown · Grade <b>{esc(state["performance"]["grade"])}</b></div>'
            f'<div>🔴 High: <b>{s["high_count"]}</b> · 🟡 Watch: <b>{s["watch_count"]}</b></div>'
            f'<div>💰 Open: <b>{esc(format_inr(s["total_outstanding"], state["currency"]))}</b></div></div>',
            unsafe_allow_html=True,
        )
        st.write("")
        b1, b2 = st.columns(2)
        if b1.button("☀️ Light" if state["theme_mode"] == "dark" else "🌙 Dark", key="side_theme_btn", width="stretch"):
            _toggle_theme(db, state["theme_mode"])
        if b2.button("Reset Demo", key="sidebar_reset_demo", width="stretch"):
            db.reset_to_demo(); st.session_state.pop("trained_ml_bundle", None); st.session_state["nav_page"] = "Executive Summary"; st.rerun()

    page = st.session_state["nav_page"]
    if page == "Executive Summary": page_executive_summary(db, state)
    elif page == "Overview": page_overview(db, state)
    elif page == "Invoice Management": page_invoice_management(db, state)
    elif page == "What-If Simulator": page_what_if_simulator(db, state)
    elif page == "AI Risk Analytics": page_ai_analytics(db, state)
    elif page == "Customer 360°": page_customer_360(db, state)
    elif page == "Payment Tracking": page_payment_tracking(db, state)
    elif page == "Reports & Downloads": page_reports(db, state)
    elif page == "Data Management": page_data_management(db, state)
    elif page == "Settings": page_settings(db, state)


if __name__ == "__main__":
    main()
