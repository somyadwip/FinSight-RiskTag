# FinSight RiskTag — B2B Receivables Risk & Cash-Flow Intelligence

**Repository:** https://github.com/somyadwip/FinSight-RiskTag

FinSight RiskTag is a streamlined 6-screen B2B receivables risk management, payment promise tracking, and cash-flow intelligence platform built with **Streamlit**, **SQLite / optional PostgreSQL**, **scikit-learn**, **Plotly**, **matplotlib**, **fpdf2**, and **openpyxl**.

---

## 6 Consolidated Screens

1. **Overview & Import** — 4 non-truncating KPI cards (`Total Open Receivables`, `High-Risk Exposure`, `Watch Exposure`, `Expected Collection`), CSV/Excel (`.xlsx`) upload with missing-column validation and `Retry / Clear Error`, sample CSV download, invalid CSV simulation, and priority invoices snapshot.
2. **Invoice Risk** — Risk filter pills (`All`, `High Risk`, `Watch`, `On-Track`), search & sort, scored invoice table, plain-English risk reasons, factor contribution chart, polite check-in message (copy + WhatsApp Web link), quick jump to the Payment & Promise Tracker, and a collapsible ML Holdout Metrics & Feature Importance panel.
3. **What-If Simulator** — Read-only partial-payment & timing simulator showing projected risk score/ML probability, tier transition (`HIGH → WATCH`), and exact minimum ₹ needed to clear High Risk.
4. **Customer 360°** — Buyer reliability grade (`A–D`), total open exposure, overdue balance, full invoice & payment ledger, and a repeat-order credit check card (`Approve` / `Approve with Advance` / `Hold`).
5. **Payment & Promise Tracker** — Log Promise-to-Pay dates or record Single Invoice / On-Account FIFO partial payments (`UPI`, `NEFT`, `Cash`, `Cheque`) with strict validation, live remaining-balance recalculation, and automatic `HIGH → WATCH • PARTIAL PAID` downgrade.
6. **Owner Summary & Reports** — `"Last updated from Accountant Desk"` sync banner, Friday Supplier Payment target & exposure chart, and an equal-height 2×2 download grid (Invoice Risk PDF, Customer 360° PDF, Business Risk Summary PDF, Monthly Financial PDF & Excel `.xlsx`).

A compact **Reset Demo** button is pinned at the bottom of the sidebar to restore the 19 representative demo invoices (`INV-104`–`INV-122`, `Party A`–`Party S`).

---

## Local Setup & Run

```bash
# 1. Create virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch Streamlit app
streamlit run app.py
```

## Run Tests

```bash
./.venv/Scripts/pytest.exe tests/test_finsight.py -v
```
