# FinSight RiskTag — AI-Powered Financial Risk Management System

**Live App:** https://finsight-risktag.streamlit.app/  
**Repository:** https://github.com/somyadwip/FinSight-RiskTag

FinSight RiskTag is a B2B receivables risk management, payment promise tracking, and cash-flow intelligence platform built with **Streamlit**, **SQLite / optional PostgreSQL**, **scikit-learn**, **Plotly**, **matplotlib**, and **fpdf2**.

---

## What Was Preserved from v1
- **Original 19 sample invoices** (`INV-104` to `INV-122`, `Party A` to `Party S`)
- **Rule-based risk engine** (`HIGH RISK` / `WATCH` / `ON-TRACK` / `SETTLED`, exact base formula and partial-payment downgrade rule)
- **Invoice search, filter, sort, and detailed explanations**
- **Promise-to-pay tracking & partial payment recording** (real-time remaining balance)
- **Owner Cash Summary** (expected collection, high-risk exposure, partial payments received, updated balance, exposure bar, latest activity handoff banner)
- **CSV import, validation, sample CSV download, bad CSV test, and CSV export**
- **Ready-to-copy polite check-in reminder messages** (never sent automatically)
- **Reset Demo** button
- Original offline prototype `index.html` remains preserved in the repo untouched.

---

## What's New in v2
1. **Premium Dark Navy & Blue Fintech UI** — 7-page sidebar navigation:
   - Dashboard (Owner Cash Summary + Smart Alerts + Quick CSV Import)
   - Invoice Management (filter, search, sort, factor breakdown, reminders, add/delete invoice)
   - AI Risk Analytics (portfolio analytics + real ML Lab)
   - Customer Insights (risk matrix, exposure charts, profiles & notes)
   - Payment Tracking (promise-to-pay, partial/full payments, collection priority queue, history logs)
   - Reports (4 downloadable PDF reports + CSV exports)
   - Settings (thresholds, currency, DB status, JSON/SQLite backups, Reset Demo)
2. **Honest, Leakage-Free Machine Learning Pipeline**
   - Supports **Random Forest**, **Logistic Regression**, and **Decision Tree** classification (late-payment probability) plus **Random Forest**, **Ridge Regression**, and **Decision Tree** regression (**payment delay days prediction**).
   - Uses **only pre-due features** (`amount`, `log_amount`, `avg_past_delay_days`, `usual_order_size`, `order_size_ratio`, `payment_terms_days`, `due_month`, `due_dayofweek`) to avoid data leakage.
   - Strictly refuses to train or generate fake predictions when insufficient labeled historical outcomes exist (<20 settled invoices or <5 per class).
   - Provides per-invoice local driver explanations and clearly separates **Rule-Based Heuristic Scores** from **Trained ML Predictions**.
   - Allows uploading a real historical settled-invoice CSV (`Actual Paid Date`, `Payment Delay Days`, or `Is Late`) or accumulating outcomes as active invoices settle.
3. **Downloadable PDF Reports** (`fpdf2` + embedded `matplotlib` charts):
   - Individual Invoice Risk Report
   - Customer Financial Risk Report
   - Overall Business Risk Report
   - Monthly Financial Summary
4. **Persistent Storage Layer**
   - **Default:** Local SQLite (`data/finsight_risktag.db`) with WAL mode, foreign keys, and parameterized queries.
   - **Optional Cloud Durability:** Set `DATABASE_URL` in environment variables or Streamlit Community Cloud Secrets (e.g., free Neon or Supabase PostgreSQL) and install `psycopg2-binary` so data survives container restarts.
   - Downloadable **JSON full backup & restore** and **SQLite DB file** from Settings.
5. **Security & CSV Validation**
   - Validates extension, max size (10 MB), required columns, duplicate headers, invalid amounts/balances/dates, and duplicate Invoice IDs (within file and against DB).
   - Handles UTF-8 BOM, quoted values, Indian currency strings (`₹1,20,000`, `INR`, `Rs.`), and DD/MM/YYYY or YYYY-MM-DD dates.
   - Sanitizes formula characters on CSV export and escapes HTML in UI cards.
   - Automated tests verify core functionality (`pytest`).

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
pytest tests/test_finsight.py -v
```

---

## Optional: Cloud-Durable PostgreSQL on Streamlit Community Cloud

Streamlit Community Cloud uses an ephemeral container filesystem, so local SQLite files may reset on redeployment or container sleep. To make data permanently cloud-durable using a free Postgres provider (e.g., **Neon** or **Supabase**):

1. Uncomment or add `psycopg2-binary>=2.9` to `requirements.txt`.
2. In Streamlit Community Cloud → **App Settings → Secrets**, add:
   ```toml
   DATABASE_URL = "postgresql://USER:PASSWORD@HOST:5432/DBNAME?sslmode=require"
   ```
3. Never commit secrets or `.streamlit/secrets.toml` to Git.
