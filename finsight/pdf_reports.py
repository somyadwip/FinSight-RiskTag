"""Professional downloadable PDF reports using fpdf2 and matplotlib charts."""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from fpdf import FPDF

from finsight.config import APP_NAME, format_date_display, format_inr

# Light neutral & forest sage palette matching dashboard branding
NAVY_RGB = (47, 82, 65)
BLUE_RGB = (47, 82, 65)
CYAN_RGB = (46, 125, 91)
LIGHT_BG_RGB = (244, 247, 243)
BORDER_RGB = (226, 230, 224)
TEXT_RGB = (31, 36, 33)
MUTED_RGB = (82, 92, 85)
RED_RGB = (184, 80, 66)
AMBER_RGB = (200, 138, 59)
GREEN_RGB = (46, 125, 91)


def _safe_text(val: Any) -> str:
    """Convert Unicode symbols (such as ₹, —, ×) to safe Latin-1 text for core PDF fonts."""
    s = str(val if val is not None else "")
    replacements = {
        "₹": "Rs. ",
        "—": "-",
        "–": "-",
        "×": "x",
        "•": "|",
        "“": '"',
        "”": '"',
        "’": "'",
        "‘": "'",
        "…": "...",
    }
    for src, dst in replacements.items():
        s = s.replace(src, dst)
    return s.encode("latin-1", "replace").decode("latin-1")


def _pdf_inr(val: float | int | None) -> str:
    return _safe_text(format_inr(val, symbol="₹"))


def _risk_color(risk: str) -> tuple[int, int, int]:
    if risk in ("HIGH", "High Risk"):
        return RED_RGB
    if risk in ("WATCH", "Medium Risk"):
        return AMBER_RGB
    return GREEN_RGB


class FinSightPDF(FPDF):
    def __init__(self, report_title: str, company_name: str = APP_NAME):
        super().__init__(orientation="P", unit="mm", format="A4")
        self.report_title = _safe_text(report_title)
        self.company_name = _safe_text(company_name)
        self.generated_at = datetime.now().strftime("%d %b %Y, %H:%M")
        self.set_auto_page_break(auto=True, margin=16)
        self.set_margins(14, 14, 14)

    def header(self) -> None:
        self.set_fill_color(*NAVY_RGB)
        self.rect(0, 0, 210, 27, "F")
        self.set_fill_color(*BLUE_RGB)
        self.rect(0, 27, 140, 1.6, "F")
        self.set_fill_color(*CYAN_RGB)
        self.rect(140, 27, 70, 1.6, "F")

        # Brand badge box
        self.set_fill_color(*BLUE_RGB)
        self.rect(14, 6.2, 8.5, 8.5, "F")
        self.set_xy(14, 6.8)
        self.set_font("Helvetica", "B", 9.5)
        self.set_text_color(255, 255, 255)
        self.cell(8.5, 7.2, "FR", align="C")

        self.set_xy(25, 5.8)
        self.set_font("Helvetica", "B", 14.5)
        self.set_text_color(255, 255, 255)
        self.cell(108, 7, self.company_name, new_x="RIGHT", new_y="TOP")

        self.set_font("Helvetica", "", 8)
        self.set_text_color(186, 214, 245)
        self.cell(0, 7, _safe_text(f"Generated: {self.generated_at}"), align="R", new_x="LMARGIN", new_y="NEXT")

        self.set_x(25)
        self.set_font("Helvetica", "", 9.5)
        self.set_text_color(165, 224, 252)
        self.cell(0, 6, self.report_title, new_x="LMARGIN", new_y="NEXT")
        self.set_y(33)

    def footer(self) -> None:
        self.set_y(-13)
        self.set_draw_color(*BORDER_RGB)
        self.line(14, self.get_y() - 1, 196, self.get_y() - 1)
        self.set_font("Helvetica", "I", 7.3)
        self.set_text_color(*MUTED_RGB)
        self.cell(130, 6, _safe_text(f"{self.company_name} | Confidential Report | Heuristic scores are rule-based unless labeled ML"))
        self.cell(0, 6, f"Page {self.page_no()}/{{nb}}", align="R")

    def section_title(self, text: str) -> None:
        if self.get_y() > 250:
            self.add_page()
        self.ln(3.5)
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(*NAVY_RGB)
        self.cell(0, 6.8, _safe_text(text), new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(*BLUE_RGB)
        self.set_line_width(0.6)
        self.line(14, self.get_y(), 42, self.get_y())
        self.set_draw_color(*CYAN_RGB)
        self.line(42, self.get_y(), 56, self.get_y())
        self.set_draw_color(*BORDER_RGB)
        self.set_line_width(0.2)
        self.ln(3)

    def kpi_row(self, items: list[tuple[str, str, tuple[int, int, int] | None]]) -> None:
        usable_w = 182
        gap = 3.2
        box_w = (usable_w - gap * (len(items) - 1)) / len(items)
        y0 = self.get_y()
        for idx, (label, value, color) in enumerate(items):
            x = 14 + idx * (box_w + gap)
            accent = color or BLUE_RGB
            self.set_fill_color(*LIGHT_BG_RGB)
            self.set_draw_color(*BORDER_RGB)
            self.rect(x, y0, box_w, 18.5, "DF")
            self.set_fill_color(*accent)
            self.rect(x, y0, box_w, 1.3, "F")
            self.set_xy(x + 3.2, y0 + 3.2)
            self.set_font("Helvetica", "B", 6.8)
            self.set_text_color(*MUTED_RGB)
            self.cell(box_w - 6, 4, _safe_text(label.upper()), align="L")
            self.set_xy(x + 3.2, y0 + 8.5)
            self.set_font("Helvetica", "B", 10.8)
            self.set_text_color(*(color or NAVY_RGB))
            self.cell(box_w - 6, 7, _safe_text(value), align="L")
        self.set_y(y0 + 22)

    def kv_table(self, pairs: list[tuple[str, str]]) -> None:
        self.set_font("Helvetica", "", 9)
        for i, (k, v) in enumerate(pairs):
            if self.get_y() > 268:
                self.add_page()
            fill = i % 2 == 0
            self.set_fill_color(*LIGHT_BG_RGB if fill else (255, 255, 255))
            self.set_text_color(*MUTED_RGB)
            self.set_font("Helvetica", "B", 8.5)
            self.cell(58, 6.5, _safe_text(k), border=1, fill=fill)
            self.set_text_color(*TEXT_RGB)
            self.set_font("Helvetica", "", 8.5)
            self.cell(124, 6.5, _safe_text(v), border=1, fill=fill, new_x="LMARGIN", new_y="NEXT")

    def data_table(self, headers: list[str], rows: list[list[str]], col_widths: list[float]) -> None:
        # Header
        self.set_fill_color(*NAVY_RGB)
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 7.8)
        for h, w in zip(headers, col_widths):
            self.cell(w, 7, _safe_text(h), border=1, fill=True, align="L")
        self.ln()
        self.set_font("Helvetica", "", 7.5)
        for r_idx, row in enumerate(rows):
            if self.get_y() > 268:
                self.add_page()
                self.set_fill_color(*NAVY_RGB)
                self.set_text_color(255, 255, 255)
                self.set_font("Helvetica", "B", 7.8)
                for h, w in zip(headers, col_widths):
                    self.cell(w, 7, _safe_text(h), border=1, fill=True, align="L")
                self.ln()
                self.set_font("Helvetica", "", 7.5)
            fill = r_idx % 2 == 0
            self.set_fill_color(*LIGHT_BG_RGB if fill else (255, 255, 255))
            self.set_text_color(*TEXT_RGB)
            for cell, w in zip(row, col_widths):
                txt = _safe_text(cell)
                max_chars = max(6, int(w * 0.55))
                if len(txt) > max_chars:
                    txt = txt[: max_chars - 2] + ".."
                self.cell(w, 6.2, txt, border=1, fill=fill, align="L")
            self.ln()

    def bullet_list(self, items: list[str]) -> None:
        self.set_font("Helvetica", "", 9)
        self.set_text_color(*TEXT_RGB)
        for item in items:
            if self.get_y() > 268:
                self.add_page()
            self.set_x(16)
            self.multi_cell(178, 5.5, _safe_text(f"- {item}"), new_x="LMARGIN", new_y="NEXT")

    def embed_chart(self, png_bytes: bytes, height_mm: float = 65) -> None:
        if self.get_y() + height_mm > 272:
            self.add_page()
        bio = io.BytesIO(png_bytes)
        self.image(bio, x=18, y=self.get_y(), w=174, h=height_mm)
        self.set_y(self.get_y() + height_mm + 4)


def _fig_to_png(fig: plt.Figure) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def _risk_distribution_chart(enriched_invoices: list[dict[str, Any]]) -> bytes:
    counts = {
        "High Risk": sum(1 for i in enriched_invoices if i["risk"] == "HIGH"),
        "Watch (Med)": sum(1 for i in enriched_invoices if i["risk"] == "WATCH"),
        "On-Track (Low)": sum(1 for i in enriched_invoices if i["risk"] == "ON-TRACK"),
        "Settled": sum(1 for i in enriched_invoices if i["risk"] == "SETTLED"),
    }
    exposure = {
        "High Risk": sum(float(i["outstanding_balance"]) for i in enriched_invoices if i["risk"] == "HIGH"),
        "Watch (Med)": sum(float(i["outstanding_balance"]) for i in enriched_invoices if i["risk"] == "WATCH"),
        "On-Track (Low)": sum(float(i["outstanding_balance"]) for i in enriched_invoices if i["risk"] == "ON-TRACK"),
        "Settled": 0.0,
    }
    colors = ["#B85042", "#C88A3B", "#2E7D5B", "#2F5241"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.2))
    fig.patch.set_facecolor("white")

    labels = list(counts.keys())
    ax1.bar(labels, list(counts.values()), color=colors, width=0.58)
    ax1.set_title("Invoice Count by Risk Category", fontsize=10, fontweight="bold", color="#1F2421")
    ax1.set_ylabel("Invoices", fontsize=8)
    ax1.tick_params(axis="x", labelsize=7.5, rotation=12)
    ax1.grid(axis="y", alpha=0.3, linestyle="--")

    ax2.bar(labels[:3], [exposure[k] / 1000.0 for k in labels[:3]], color=colors[:3], width=0.55)
    ax2.set_title("Outstanding Exposure (Rs. Thousands)", fontsize=10, fontweight="bold", color="#1F2421")
    ax2.set_ylabel("Rs. (K)", fontsize=8)
    ax2.tick_params(axis="x", labelsize=7.5, rotation=12)
    ax2.grid(axis="y", alpha=0.3, linestyle="--")

    fig.tight_layout()
    return _fig_to_png(fig)


def _invoice_factors_chart(invoice: dict[str, Any]) -> bytes:
    factors = [f for f in invoice.get("factors", []) if f.get("max_points", 0) > 0]
    names = [f["factor"] for f in factors]
    pts = [f["points"] for f in factors]
    max_pts = [f["max_points"] for f in factors]

    fig, ax = plt.subplots(figsize=(8.6, 2.7))
    y = range(len(names))
    ax.barh(y, max_pts, color="#e2e8f0", height=0.5, label="Max Possible Points")
    bar_colors = ["#B85042" if p >= 25 else "#C88A3B" if p > 0 else "#2E7D5B" for p in pts]
    ax.barh(y, pts, color=bar_colors, height=0.5, label="Assigned Points")
    ax.set_yticks(list(y))
    ax.set_yticklabels(names, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Heuristic Risk Points", fontsize=8.5)
    ax.set_title("Risk Factor Score Breakdown (Rule-Based Heuristic)", fontsize=10, fontweight="bold", color="#1F2421")
    ax.legend(loc="lower right", fontsize=7.5)
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    fig.tight_layout()
    return _fig_to_png(fig)


def _monthly_trend_chart(monthly_df: pd.DataFrame) -> bytes:
    fig, ax = plt.subplots(figsize=(9.0, 3.2))
    x = range(len(monthly_df))
    w = 0.28
    ax.bar([i - w for i in x], monthly_df["Due"] / 1000.0, width=w, color="#2F5241", label="Due Amount")
    ax.bar(x, monthly_df["Outstanding"] / 1000.0, width=w, color="#B85042", label="Outstanding")
    ax.bar([i + w for i in x], monthly_df["Payments Received"] / 1000.0, width=w, color="#2E7D5B", label="Payments Received")
    ax.set_xticks(list(x))
    ax.set_xticklabels(monthly_df["Month"].tolist(), fontsize=8, rotation=15)
    ax.set_ylabel("Rs. (Thousands)", fontsize=8.5)
    ax.set_title("Monthly Financial Overview (Rs. Thousands)", fontsize=10, fontweight="bold", color="#1F2421")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    fig.tight_layout()
    return _fig_to_png(fig)


def _customer_exposure_chart(cust_df: pd.DataFrame) -> bytes:
    top = cust_df.head(10)
    fig, ax = plt.subplots(figsize=(9.0, 3.2))
    colors = ["#B85042" if t == "High Risk" else "#C88A3B" if t == "Medium Risk" else "#2E7D5B" for t in top["Risk Tier"]]
    ax.barh(top["Customer"], top["Outstanding Balance"] / 1000.0, color=colors)
    ax.invert_yaxis()
    ax.set_xlabel("Outstanding Balance (Rs. Thousands)", fontsize=8.5)
    ax.set_title("Top Customers by Risk & Outstanding Exposure", fontsize=10, fontweight="bold", color="#1F2421")
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    fig.tight_layout()
    return _fig_to_png(fig)


# ---------------- 4 Public Report Generators ----------------

def build_invoice_risk_pdf(
    invoice: dict[str, Any],
    payments: list[dict[str, Any]] | None = None,
    promises: list[dict[str, Any]] | None = None,
    company_name: str = APP_NAME,
) -> bytes:
    pdf = FinSightPDF(f"Individual Invoice Risk Report - {invoice['id']}", company_name=company_name)
    pdf.alias_nb_pages()
    pdf.add_page()

    pdf.kpi_row([
        ("Invoice Amount", _pdf_inr(invoice["amount"]), NAVY_RGB),
        ("Outstanding", _pdf_inr(invoice["outstanding_balance"]), _risk_color(invoice["risk"])),
        ("Risk Score", f"{invoice['score']} / 100", _risk_color(invoice["risk"])),
        ("Classification", f"{invoice['risk']} ({invoice['risk_tier']})", _risk_color(invoice["risk"])),
    ])

    pdf.section_title("Invoice Information")
    pdf.kv_table([
        ("Invoice ID", str(invoice["id"])),
        ("Customer", str(invoice["customer"])),
        ("Invoice Date", format_date_display(invoice.get("invoice_date"))),
        ("Due Date", format_date_display(invoice.get("due_date"))),
        ("Due Date Status", str(invoice.get("due_status", "-"))),
        ("Promise-to-Pay Status", str(invoice.get("promise_status", "None"))),
        ("Paid Amount", _pdf_inr(invoice.get("paid_amount", 0))),
        ("Avg Past Delay Days", "Not provided" if invoice.get("avg_past_delay_days") is None else f"{invoice['avg_past_delay_days']:g} days"),
        ("Usual Order Size", "Not provided" if invoice.get("usual_order_size") is None else _pdf_inr(invoice["usual_order_size"])),
        ("Scoring Methodology", "Rule-Based Heuristic Score (not a trained ML model prediction)"),
    ])

    pdf.section_title("Risk Factor Breakdown")
    pdf.embed_chart(_invoice_factors_chart(invoice), height_mm=56)

    pdf.section_title("Why Was This Invoice Flagged?")
    pdf.bullet_list(invoice.get("reasons", []))

    pdf.section_title("Suggested Next Action & Recommendations")
    pdf.bullet_list([
        invoice.get("action", "Continue with normal reminder schedule."),
        f"Collection priority index: {invoice.get('collection_priority', 0):.1f}.",
        "Verify invoice acknowledgement and GST/PO details with the customer before escalating.",
    ])

    if payments:
        pdf.section_title("Payment History")
        rows = [
            [format_date_display(p["payment_date"]), _pdf_inr(p["amount"]), str(p["mode"]), str(p.get("reference") or "-")]
            for p in payments
        ]
        pdf.data_table(["Date", "Amount", "Mode", "Reference"], rows, [36, 42, 42, 62])

    if promises:
        pdf.section_title("Promise-to-Pay History")
        rows = [
            [format_date_display(pr["promise_date"]), str(pr.get("status", "ACTIVE")), str(pr.get("note") or "-"), str(pr.get("created_at", ""))[:10]]
            for pr in promises
        ]
        pdf.data_table(["Promise Date", "Status", "Note", "Logged On"], rows, [38, 30, 78, 36])

    return bytes(pdf.output())


def build_customer_risk_pdf(
    customer_name: str,
    customer_invoices: list[dict[str, Any]],
    customer_profile: dict[str, Any] | None = None,
    payments: list[dict[str, Any]] | None = None,
    company_name: str = APP_NAME,
) -> bytes:
    pdf = FinSightPDF(f"Customer Financial Risk Report - {customer_name}", company_name=company_name)
    pdf.alias_nb_pages()
    pdf.add_page()

    total_billed = sum(float(i["amount"]) for i in customer_invoices)
    total_bal = sum(float(i["outstanding_balance"]) for i in customer_invoices)
    avg_score = round(sum(float(i["score"]) for i in customer_invoices) / max(1, len(customer_invoices)), 1)
    high_cnt = sum(1 for i in customer_invoices if i["risk"] == "HIGH")
    tier = "High Risk" if high_cnt > 0 or avg_score >= 55 else ("Medium Risk" if avg_score >= 20 else "Low Risk")

    pdf.kpi_row([
        ("Total Billed", _pdf_inr(total_billed), NAVY_RGB),
        ("Outstanding", _pdf_inr(total_bal), _risk_color(tier)),
        ("Avg Risk Score", f"{avg_score} / 100", _risk_color(tier)),
        ("Customer Tier", tier, _risk_color(tier)),
    ])

    pdf.section_title("Customer Profile")
    prof = customer_profile or {}
    pdf.kv_table([
        ("Customer Name", customer_name),
        ("Total Invoices", str(len(customer_invoices))),
        ("High Risk Invoices", str(high_cnt)),
        ("Contact Email", str(prof.get("contact_email") or "Not recorded")),
        ("Contact Phone", str(prof.get("contact_phone") or "Not recorded")),
        ("Notes", str(prof.get("notes") or "-")),
    ])

    pdf.section_title("Invoice Risk Distribution")
    pdf.embed_chart(_risk_distribution_chart(customer_invoices), height_mm=58)

    pdf.section_title("Customer Invoices")
    rows = [
        [
            str(i["id"]),
            _pdf_inr(i["amount"]),
            _pdf_inr(i["outstanding_balance"]),
            format_date_display(i["due_date"]),
            str(i["risk"]),
            f"{i['score']}/100",
        ]
        for i in customer_invoices
    ]
    pdf.data_table(["Invoice", "Amount", "Balance", "Due Date", "Risk", "Score"], rows, [28, 34, 34, 34, 28, 24])

    if payments:
        pdf.section_title("Recorded Payments")
        pay_rows = [
            [str(p["invoice_id"]), format_date_display(p["payment_date"]), _pdf_inr(p["amount"]), str(p["mode"])]
            for p in payments
        ]
        pdf.data_table(["Invoice", "Payment Date", "Amount", "Mode"], pay_rows, [38, 46, 48, 50])

    pdf.section_title("Recommendations")
    recs = []
    if high_cnt > 0:
        recs.append(f"Prioritize immediate follow-up on {high_cnt} High Risk invoice(s) totaling {_pdf_inr(sum(i['outstanding_balance'] for i in customer_invoices if i['risk']=='HIGH'))}.")
    if total_bal > 0:
        recs.append("Confirm expected payment dates for all open invoices and log them in the Promise Tracker.")
    else:
        recs.append("All invoices for this customer are fully settled. Maintain standard credit terms.")
    recs.append("Review order-size ratio trends before extending additional high-value credit.")
    pdf.bullet_list(recs)

    return bytes(pdf.output())


def build_business_risk_pdf(
    summary: dict[str, Any],
    enriched_invoices: list[dict[str, Any]],
    cust_df: pd.DataFrame,
    company_name: str = APP_NAME,
) -> bytes:
    pdf = FinSightPDF("Overall Business Risk Report", company_name=company_name)
    pdf.alias_nb_pages()
    pdf.add_page()

    pdf.kpi_row([
        ("Total Receivables", _pdf_inr(summary["total_outstanding"]), NAVY_RGB),
        ("High-Risk Exposure", _pdf_inr(summary["high_risk_exposure"]), RED_RGB),
        ("Collected to Date", _pdf_inr(summary["total_received"]), GREEN_RGB),
        ("Collection Rate", f"{summary['collection_rate_pct']:.1f}%", BLUE_RGB),
    ])

    pdf.section_title("Executive Portfolio Summary")
    pdf.kv_table([
        ("Total Invoices Analysed", f"{summary['total_invoices']} ({summary['open_invoices']} open, {summary['settled_invoices']} settled)"),
        ("Risk Breakdown", f"{summary['high_count']} High Risk | {summary['watch_count']} Watch | {summary['on_track_count']} On-Track/Settled"),
        ("Overdue Invoices", f"{summary['overdue_count']} ({_pdf_inr(summary['overdue_exposure'])} overdue)"),
        ("Expected Collection", _pdf_inr(summary["expected_collection"])),
        ("Average Heuristic Risk Score", f"{summary['avg_risk_score']} / 100"),
        ("Average Past Delay", f"{summary['avg_past_delay']} days" if summary["avg_past_delay"] is not None else "Not provided"),
    ])

    if enriched_invoices:
        pdf.section_title("Portfolio Risk Distribution")
        pdf.embed_chart(_risk_distribution_chart(enriched_invoices), height_mm=58)

    if not cust_df.empty:
        pdf.section_title("Customer Risk Exposure")
        pdf.embed_chart(_customer_exposure_chart(cust_df), height_mm=58)

        rows = [
            [
                str(r["Customer"]),
                str(r["Risk Tier"]),
                str(r["Total Invoices"]),
                _pdf_inr(r["Outstanding Balance"]),
                f"{r['Avg Risk Score']:.1f}",
            ]
            for _, r in cust_df.head(12).iterrows()
        ]
        pdf.data_table(["Customer", "Tier", "Invoices", "Outstanding", "Avg Score"], rows, [56, 32, 24, 42, 28])

    pdf.section_title("Priority Follow-Up Invoices")
    priority = sorted(
        [i for i in enriched_invoices if i["outstanding_balance"] > 0],
        key=lambda x: (-x["collection_priority"], -x["score"]),
    )[:12]
    if priority:
        p_rows = [
            [str(i["id"]), str(i["customer"]), _pdf_inr(i["outstanding_balance"]), format_date_display(i["due_date"]), str(i["risk"]), f"{i['score']}/100"]
            for i in priority
        ]
        pdf.data_table(["Invoice", "Customer", "Balance", "Due Date", "Risk", "Score"], p_rows, [26, 40, 36, 32, 26, 22])
    else:
        pdf.bullet_list(["All active invoices are settled."])

    pdf.section_title("Strategic Recommendations")
    pdf.bullet_list([
        "Focus collection calls on High Risk and overdue accounts first to protect working capital.",
        "Request formal promise-to-pay dates for all Watch-tier invoices due within the next 7 days.",
        "Record partial receipts and actual settlement dates promptly so ML training data accumulates accurately.",
        "Note: Risk scores above are rule-based heuristic indicators until sufficient settled history is uploaded for ML training.",
    ])

    return bytes(pdf.output())


def build_monthly_summary_pdf(
    selected_month: str,
    enriched_invoices: list[dict[str, Any]],
    payments: list[dict[str, Any]],
    monthly_df: pd.DataFrame,
    company_name: str = APP_NAME,
) -> bytes:
    pdf = FinSightPDF(f"Monthly Financial Summary - {selected_month}", company_name=company_name)
    pdf.alias_nb_pages()
    pdf.add_page()

    month_due = [i for i in enriched_invoices if str(i.get("due_date") or "").startswith(selected_month)]
    month_pays = [p for p in payments if str(p.get("payment_date") or "").startswith(selected_month)]

    due_total = sum(float(i["amount"]) for i in month_due)
    open_total = sum(float(i["outstanding_balance"]) for i in month_due)
    pay_total = sum(float(p["amount"]) for p in month_pays)
    high_cnt = sum(1 for i in month_due if i["risk"] == "HIGH")

    pdf.kpi_row([
        ("Due This Month", _pdf_inr(due_total), NAVY_RGB),
        ("Open Balance", _pdf_inr(open_total), AMBER_RGB if open_total > 0 else GREEN_RGB),
        ("Payments Logged", _pdf_inr(pay_total), GREEN_RGB),
        ("High Risk Count", str(high_cnt), RED_RGB if high_cnt > 0 else GREEN_RGB),
    ])

    if not monthly_df.empty:
        pdf.section_title("Multi-Month Cash Flow Trend")
        pdf.embed_chart(_monthly_trend_chart(monthly_df), height_mm=60)

    pdf.section_title(f"Invoices Due in {selected_month}")
    if month_due:
        rows = [
            [str(i["id"]), str(i["customer"]), _pdf_inr(i["amount"]), _pdf_inr(i["outstanding_balance"]), format_date_display(i["due_date"]), str(i["risk"])]
            for i in month_due
        ]
        pdf.data_table(["Invoice", "Customer", "Amount", "Balance", "Due Date", "Risk"], rows, [26, 40, 32, 32, 30, 22])
    else:
        pdf.bullet_list([f"No invoices have a due date in {selected_month}."])

    pdf.section_title(f"Payments Received in {selected_month}")
    if month_pays:
        pay_rows = [
            [str(p["invoice_id"]), str(p.get("customer") or "-"), format_date_display(p["payment_date"]), _pdf_inr(p["amount"]), str(p["mode"])]
            for p in month_pays
        ]
        pdf.data_table(["Invoice", "Customer", "Date", "Amount", "Mode"], pay_rows, [28, 42, 34, 38, 40])
    else:
        pdf.bullet_list([f"No payments were logged in {selected_month}."])

    return bytes(pdf.output())
