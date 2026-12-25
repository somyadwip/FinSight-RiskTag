"""Centralized premium fintech SaaS design system for FinSight RiskTag.

Supports both Dark (deep navy + electric blue/cyan) and Light (porcelain + royal blue)
modes with consistent tokens, Plotly styling, responsive grids, and reusable HTML
components. All dynamic strings are HTML-escaped to prevent injection.
"""

from __future__ import annotations

import html
from typing import Any

import plotly.graph_objects as go

DARK_TOKENS: dict[str, str] = {
    "mode": "dark",
    "app_bg": "radial-gradient(circle at 12% 0%, #102442 0%, #07101f 40%, #050a14 100%)",
    "sidebar_bg": "linear-gradient(180deg, #091326 0%, #060d1a 100%)",
    "sidebar_border": "#192d4b",
    "surface": "rgba(13, 25, 45, 0.88)",
    "surface_solid": "#0e1b30",
    "surface_elev": "linear-gradient(155deg, rgba(19, 36, 63, 0.94), rgba(10, 20, 38, 0.96))",
    "surface_soft": "rgba(25, 45, 75, 0.36)",
    "border": "#1d3354",
    "border_strong": "#2d4c7c",
    "border_hover": "#38bdf8",
    "text": "#e8effa",
    "text_strong": "#f8fafc",
    "text_muted": "#94a3b8",
    "text_dim": "#64748b",
    "accent": "#3b82f6",
    "accent_cyan": "#22d3ee",
    "accent_soft": "rgba(59, 130, 246, 0.14)",
    "accent_border": "rgba(56, 189, 248, 0.34)",
    "shadow": "0 6px 24px rgba(0, 0, 0, 0.28)",
    "shadow_hover": "0 12px 30px rgba(37, 99, 235, 0.22)",
    "red": "#f87171",
    "red_bg": "rgba(239, 68, 68, 0.13)",
    "red_border": "rgba(239, 68, 68, 0.36)",
    "amber": "#fbbf24",
    "amber_bg": "rgba(245, 158, 11, 0.13)",
    "amber_border": "rgba(245, 158, 11, 0.36)",
    "green": "#34d399",
    "green_bg": "rgba(16, 185, 129, 0.13)",
    "green_border": "rgba(16, 185, 129, 0.36)",
    "blue": "#60a5fa",
    "blue_bg": "rgba(59, 130, 246, 0.13)",
    "blue_border": "rgba(59, 130, 246, 0.36)",
    "plot_bg": "rgba(10, 20, 36, 0.58)",
    "plot_grid": "rgba(148, 163, 184, 0.12)",
    "plot_text": "#cbd5e1",
    "bar_track": "#152540",
    "input_bg": "#0b1629",
    "input_text": "#e8effa",
}

LIGHT_TOKENS: dict[str, str] = {
    "mode": "light",
    "app_bg": "linear-gradient(180deg, #f3f6fb 0%, #eaf0f8 100%)",
    "sidebar_bg": "linear-gradient(180deg, #0b1931 0%, #0e2142 100%)",
    "sidebar_border": "#1b335a",
    "surface": "rgba(255, 255, 255, 0.96)",
    "surface_solid": "#ffffff",
    "surface_elev": "linear-gradient(155deg, #ffffff 0%, #f8fbff 100%)",
    "surface_soft": "#edf3fb",
    "border": "#dce4f0",
    "border_strong": "#c3d1e4",
    "border_hover": "#2563eb",
    "text": "#1e293b",
    "text_strong": "#0f172a",
    "text_muted": "#475569",
    "text_dim": "#64748b",
    "accent": "#2563eb",
    "accent_cyan": "#0891b2",
    "accent_soft": "rgba(37, 99, 235, 0.09)",
    "accent_border": "rgba(37, 99, 235, 0.28)",
    "shadow": "0 4px 18px rgba(15, 23, 42, 0.06)",
    "shadow_hover": "0 10px 26px rgba(37, 99, 235, 0.14)",
    "red": "#dc2626",
    "red_bg": "rgba(220, 38, 38, 0.09)",
    "red_border": "rgba(220, 38, 38, 0.28)",
    "amber": "#b45309",
    "amber_bg": "rgba(217, 119, 6, 0.10)",
    "amber_border": "rgba(217, 119, 6, 0.28)",
    "green": "#047857",
    "green_bg": "rgba(5, 150, 105, 0.10)",
    "green_border": "rgba(5, 150, 105, 0.28)",
    "blue": "#1d4ed8",
    "blue_bg": "rgba(37, 99, 235, 0.09)",
    "blue_border": "rgba(37, 99, 235, 0.28)",
    "plot_bg": "rgba(248, 250, 252, 0.85)",
    "plot_grid": "rgba(100, 116, 139, 0.16)",
    "plot_text": "#334155",
    "bar_track": "#e2e8f0",
    "input_bg": "#ffffff",
    "input_text": "#0f172a",
}


def get_tokens(theme_mode: str = "dark") -> dict[str, str]:
    return LIGHT_TOKENS if str(theme_mode).lower() == "light" else DARK_TOKENS


def esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""))


def build_css(theme_mode: str = "dark") -> str:
    t = get_tokens(theme_mode)
    is_light = t["mode"] == "light"
    light_overrides = (
        f"""
        /* Light-mode overrides for native Streamlit widgets */
        header[data-testid="stHeader"] {{
            background: rgba(243, 246, 251, 0.92) !important;
            border-bottom: 1px solid {t['border']};
        }}
        .stMarkdown p, .stMarkdown li, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4,
        label, [data-testid="stWidgetLabel"] p, [data-testid="stCaptionContainer"] p {{
            color: {t['text']} !important;
        }}
        [data-testid="stCaptionContainer"] p {{
            color: {t['text_dim']} !important;
        }}
        [data-testid="stTextInput"] input,
        [data-testid="stNumberInput"] input,
        [data-testid="stDateInput"] input,
        [data-testid="stTextArea"] textarea,
        div[data-baseweb="select"] > div {{
            background-color: {t['input_bg']} !important;
            color: {t['input_text']} !important;
            border-color: {t['border_strong']} !important;
        }}
        .stButton > button,
        .stDownloadButton > button,
        [data-testid="stPopover"] > button,
        [data-testid="stFileUploaderDropzone"] button {{
            background-color: #ffffff !important;
            color: #0f172a !important;
            border: 1px solid #cbd5e1 !important;
        }}
        .stButton > button:hover,
        .stDownloadButton > button:hover,
        [data-testid="stPopover"] > button:hover {{
            background-color: #eff6ff !important;
            border-color: #2563eb !important;
            color: #1d4ed8 !important;
        }}
        .stButton > button[kind="primary"],
        .stDownloadButton > button[kind="primary"] {{
            background: linear-gradient(90deg, #2563eb, #0891b2) !important;
            color: #ffffff !important;
            border: 0 !important;
        }}
        .stButton > button p, .stDownloadButton > button p,
        [data-testid="stPopover"] > button p {{
            color: inherit !important;
        }}
        [data-testid="stExpander"] {{
            background-color: {t['surface_solid']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 12px !important;
        }}
        [data-testid="stFileUploader"] section,
        [data-testid="stFileUploaderDropzone"] {{
            background-color: {t['surface_solid']} !important;
            border: 1.5px dashed {t['border_strong']} !important;
            border-radius: 12px !important;
            color: {t['text']} !important;
        }}
        [data-testid="stFileUploaderDropzone"] span,
        [data-testid="stFileUploaderDropzone"] small,
        [data-testid="stFileUploaderDropzone"] div {{
            color: {t['text_muted']} !important;
        }}
        button[data-baseweb="tab"],
        button[data-baseweb="tab"] p,
        button[data-baseweb="tab"] span {{
            color: #475569 !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"],
        button[data-baseweb="tab"][aria-selected="true"] p,
        button[data-baseweb="tab"][aria-selected="true"] span {{
            color: #2563eb !important;
        }}
        """
        if is_light
        else f"""
        [data-testid="stExpander"] {{
            background-color: rgba(13, 25, 45, 0.72) !important;
            border: 1px solid {t['border']} !important;
            border-radius: 12px !important;
        }}
        [data-testid="stFileUploader"] section {{
            background-color: rgba(13, 25, 45, 0.72) !important;
            border: 1.5px dashed {t['border_strong']} !important;
            border-radius: 12px !important;
        }}
        [data-testid="stFileUploader"] section:hover {{
            border-color: {t['accent_cyan']} !important;
        }}
        """
    )

    return f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, .stApp {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }}
        .stApp {{
            background: {t['app_bg']};
            color: {t['text']};
        }}
        .block-container {{
            padding-top: 1.25rem;
            padding-bottom: 2.5rem;
            padding-left: 1.75rem;
            padding-right: 1.75rem;
            max-width: 1460px;
        }}

        /* Always keep sidebar crisp dark navy for executive identity */
        [data-testid="stSidebar"] {{
            background: {t['sidebar_bg']} !important;
            border-right: 1px solid {t['sidebar_border']};
        }}
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{
            color: #cbd5e1 !important;
        }}
        [data-testid="stSidebar"] [role="radiogroup"] {{
            gap: 0.25rem;
        }}
        [data-testid="stSidebar"] [role="radiogroup"] label {{
            border-radius: 10px;
            padding: 0.56rem 0.75rem;
            border: 1px solid transparent;
            transition: background 0.16s ease, border-color 0.16s ease;
            cursor: pointer;
            margin: 0 !important;
        }}
        [data-testid="stSidebar"] [role="radiogroup"] label:hover {{
            background: rgba(59, 130, 246, 0.14);
            border-color: rgba(56, 189, 248, 0.22);
        }}
        [data-testid="stSidebar"] [role="radiogroup"] label[data-checked="true"],
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
            background: linear-gradient(90deg, rgba(59, 130, 246, 0.26), rgba(34, 211, 238, 0.10));
            border-color: rgba(56, 189, 248, 0.42);
        }}
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {{
            color: #ffffff !important;
            font-weight: 600;
        }}
        /* Hide radio circle dot for cleaner SaaS nav feel */
        [data-testid="stSidebar"] [role="radiogroup"] label > div:first-child,
        [data-testid="stSidebar"] [data-baseweb="radio"] > div:first-child {{
            display: none !important;
        }}
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
        [data-testid="stSidebar"] [data-testid="stSelectbox"] label p {{
            color: #94a3b8 !important;
            font-size: 0.74rem !important;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }}
        [data-testid="stSidebar"] div[data-baseweb="select"] > div {{
            background-color: rgba(15, 29, 53, 0.85) !important;
            color: #f8fafc !important;
            border-color: rgba(56, 189, 248, 0.25) !important;
        }}
        [data-testid="stSidebar"] div[data-baseweb="select"] span,
        [data-testid="stSidebar"] div[data-baseweb="select"] div {{
            color: #f8fafc !important;
        }}
        [data-testid="stSidebar"] .stButton > button {{
            background-color: rgba(15, 29, 53, 0.85) !important;
            color: #f8fafc !important;
            border: 1px solid rgba(56, 189, 248, 0.28) !important;
        }}
        [data-testid="stSidebar"] .stButton > button:hover {{
            background-color: rgba(59, 130, 246, 0.25) !important;
            border-color: #38bdf8 !important;
        }}

        /* Sidebar brand header */
        .fs-brand {{
            display: flex;
            align-items: center;
            gap: 0.7rem;
            padding: 0.35rem 0.2rem 1.0rem 0.2rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.16);
            margin-bottom: 0.9rem;
        }}
        .fs-logo-mark {{
            width: 38px;
            height: 38px;
            border-radius: 10px;
            background: linear-gradient(135deg, #2563eb 0%, #06b6d4 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            color: #ffffff;
            font-weight: 800;
            font-size: 1.05rem;
            box-shadow: 0 4px 14px rgba(6, 182, 212, 0.32);
            flex-shrink: 0;
        }}
        .fs-brand-name {{
            font-size: 1.18rem;
            font-weight: 800;
            color: #f8fafc;
            letter-spacing: -0.02em;
            line-height: 1.1;
        }}
        .fs-brand-tag {{
            font-size: 0.66rem;
            letter-spacing: 0.16em;
            text-transform: uppercase;
            color: #7dd3fc;
            margin-top: 0.14rem;
            font-weight: 600;
        }}
        .fs-side-stat {{
            background: rgba(15, 29, 53, 0.72);
            border: 1px solid rgba(56, 189, 248, 0.18);
            border-radius: 11px;
            padding: 0.75rem 0.85rem;
            margin-top: 0.5rem;
            font-size: 0.78rem;
            color: #cbd5e1;
            line-height: 1.55;
        }}
        .fs-side-stat b {{ color: #f8fafc; }}

        /* Page Hero Topbar */
        .fs-topbar {{
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            flex-wrap: wrap;
            gap: 0.85rem;
            padding: 0.2rem 0 0.95rem 0;
            margin-bottom: 1.15rem;
            border-bottom: 1px solid {t['border']};
        }}
        .fs-title {{
            font-size: 1.55rem;
            font-weight: 750;
            color: {t['text_strong']};
            margin: 0;
            letter-spacing: -0.025em;
            line-height: 1.2;
        }}
        .fs-subtitle {{
            font-size: 0.86rem;
            color: {t['text_muted']};
            margin-top: 0.25rem;
            line-height: 1.45;
        }}
        .fs-topbar-right {{
            display: flex;
            align-items: center;
            gap: 0.5rem;
            flex-wrap: wrap;
        }}
        .fs-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            background: {t['accent_soft']};
            color: {t['blue']};
            border: 1px solid {t['accent_border']};
            padding: 0.30rem 0.72rem;
            border-radius: 999px;
            font-size: 0.71rem;
            font-weight: 600;
            white-space: nowrap;
            letter-spacing: 0.02em;
        }}
        .fs-pill-demo {{
            background: {t['amber_bg']};
            color: {t['amber']};
            border-color: {t['amber_border']};
        }}
        .fs-pill-live {{
            background: {t['green_bg']};
            color: {t['green']};
            border-color: {t['green_border']};
        }}
        .fs-pill-ml {{
            background: rgba(139, 92, 246, 0.14);
            color: #a78bfa;
            border-color: rgba(139, 92, 246, 0.36);
        }}

        /* Responsive KPI Grids (4 or 5 columns) */
        .fs-kpi-grid-5 {{
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 0.82rem;
            margin-bottom: 1.05rem;
        }}
        .fs-kpi-grid-4 {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.85rem;
            margin-bottom: 1.05rem;
        }}
        .fs-kpi {{
            background: {t['surface_elev']};
            border: 1px solid {t['border']};
            border-radius: 14px;
            padding: 0.98rem 1.08rem;
            box-shadow: {t['shadow']};
            transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
            position: relative;
            overflow: hidden;
            min-width: 0;
        }}
        .fs-kpi::before {{
            content: '';
            position: absolute;
            top: 0; left: 0; right: 0;
            height: 2.5px;
            background: var(--accent-line, linear-gradient(90deg, {t['accent']}, {t['accent_cyan']}));
            opacity: 0.85;
        }}
        .fs-kpi:hover {{
            transform: translateY(-2px);
            border-color: {t['border_hover']};
            box-shadow: {t['shadow_hover']};
        }}
        .fs-kpi-head {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.4rem;
        }}
        .fs-kpi-label {{
            font-size: 0.69rem;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: {t['text_muted']};
            font-weight: 650;
        }}
        .fs-kpi-icon {{
            font-size: 0.95rem;
            opacity: 0.9;
        }}
        .fs-kpi-value {{
            font-size: 1.52rem;
            font-weight: 800;
            color: {t['text_strong']};
            margin-top: 0.42rem;
            letter-spacing: -0.025em;
            font-variant-numeric: tabular-nums;
            word-break: break-word;
            line-height: 1.15;
        }}
        .fs-kpi-foot {{
            font-size: 0.74rem;
            color: {t['text_dim']};
            margin-top: 0.3rem;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        .c-red {{ color: {t['red']} !important; }}
        .c-amber {{ color: {t['amber']} !important; }}
        .c-green {{ color: {t['green']} !important; }}
        .c-blue {{ color: {t['blue']} !important; }}
        .c-cyan {{ color: {t['accent_cyan']} !important; }}

        /* Cards & Panels */
        .fs-card {{
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 14px;
            padding: 1.05rem 1.2rem;
            box-shadow: {t['shadow']};
            margin-bottom: 0.85rem;
        }}
        .fs-card h3 {{
            margin: 0 0 0.4rem 0;
            font-size: 0.98rem;
            font-weight: 700;
            color: {t['text_strong']};
            letter-spacing: -0.01em;
        }}
        .fs-card p {{
            margin: 0;
            font-size: 0.84rem;
            color: {t['text_muted']};
            line-height: 1.5;
        }}
        .fs-section-title {{
            font-size: 1.02rem;
            font-weight: 700;
            color: {t['text_strong']};
            margin: 0.85rem 0 0.55rem 0;
            letter-spacing: -0.015em;
            display: flex;
            align-items: center;
            gap: 0.45rem;
        }}

        /* Badges */
        .fs-badge {{
            display: inline-flex;
            align-items: center;
            padding: 0.22rem 0.62rem;
            border-radius: 999px;
            font-size: 0.69rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            white-space: nowrap;
        }}
        .b-high {{ background: {t['red_bg']}; color: {t['red']}; border: 1px solid {t['red_border']}; }}
        .b-watch {{ background: {t['amber_bg']}; color: {t['amber']}; border: 1px solid {t['amber_border']}; }}
        .b-on {{ background: {t['green_bg']}; color: {t['green']}; border: 1px solid {t['green_border']}; }}
        .b-settled {{ background: {t['blue_bg']}; color: {t['blue']}; border: 1px solid {t['blue_border']}; }}

        /* Exposure Bar */
        .fs-exp-bar {{
            display: flex;
            width: 100%;
            height: 13px;
            border-radius: 999px;
            overflow: hidden;
            background: {t['bar_track']};
            margin: 0.65rem 0 0.78rem 0;
        }}
        .fs-exp-seg {{ height: 100%; transition: width 0.28s ease; }}
        .fs-exp-legend {{
            display: flex;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.75rem;
            font-size: 0.80rem;
            color: {t['text_muted']};
        }}
        .fs-exp-legend b {{ color: {t['text_strong']}; }}

        /* Alerts & Activity Timeline */
        .fs-alert {{
            border-left: 3.5px solid {t['red']};
            background: {t['red_bg']};
            border-radius: 9px;
            padding: 0.60rem 0.86rem;
            margin-bottom: 0.48rem;
            font-size: 0.83rem;
            color: {t['text']};
            line-height: 1.45;
        }}
        .fs-alert-warn {{
            border-left-color: {t['amber']};
            background: {t['amber_bg']};
        }}
        .fs-alert-info {{
            border-left-color: {t['accent']};
            background: {t['blue_bg']};
        }}
        .fs-alert-ok {{
            border-left-color: {t['green']};
            background: {t['green_bg']};
        }}
        .fs-timeline {{
            border-left: 2px solid {t['border_strong']};
            margin: 0.4rem 0 0.4rem 0.45rem;
            padding-left: 0.95rem;
        }}
        .fs-tl-item {{
            position: relative;
            padding-bottom: 0.75rem;
        }}
        .fs-tl-dot {{
            position: absolute;
            left: -1.32rem;
            top: 0.22rem;
            width: 9px;
            height: 9px;
            border-radius: 50%;
            background: {t['accent_cyan']};
            border: 2px solid {t['surface_solid']};
        }}
        .fs-tl-title {{
            font-size: 0.84rem;
            font-weight: 600;
            color: {t['text_strong']};
        }}
        .fs-tl-meta {{
            font-size: 0.74rem;
            color: {t['text_dim']};
            margin-top: 0.1rem;
        }}

        /* Customer Mini Card */
        .fs-cust-row {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.6rem;
            padding: 0.62rem 0.78rem;
            border-radius: 10px;
            border: 1px solid {t['border']};
            background: {t['surface_soft']};
            margin-bottom: 0.48rem;
        }}
        .fs-cust-name {{
            font-size: 0.86rem;
            font-weight: 650;
            color: {t['text_strong']};
        }}
        .fs-cust-sub {{
            font-size: 0.74rem;
            color: {t['text_dim']};
        }}

        /* Subtle Handoff Bar */
        .fs-handoff {{
            background: {t['surface_soft']};
            border: 1px solid {t['border']};
            border-radius: 10px;
            padding: 0.60rem 0.95rem;
            font-size: 0.81rem;
            color: {t['text_muted']};
            margin-bottom: 0.95rem;
        }}
        .fs-handoff b {{ color: {t['text_strong']}; }}

        /* Button Polish */
        .stButton > button, .stDownloadButton > button {{
            border-radius: 9px !important;
            font-weight: 600 !important;
            font-size: 0.83rem !important;
            transition: transform 0.12s ease, box-shadow 0.16s ease, border-color 0.16s ease !important;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover {{
            transform: translateY(-1px);
        }}

        /* Tabs Polish */
        div[data-baseweb="tab-list"] {{
            gap: 0.35rem;
            border-bottom: 1px solid {t['border']};
        }}
        button[data-baseweb="tab"] {{
            font-weight: 600 !important;
            font-size: 0.84rem !important;
            padding: 0.55rem 0.95rem !important;
        }}

        /* Hide chrome clutter */
        footer {{ visibility: hidden; }}
        #MainMenu {{ visibility: hidden; }}

        /* Responsive Breakpoints */
        @media (max-width: 1200px) {{
            .fs-kpi-grid-5 {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
        }}
        @media (max-width: 900px) {{
            .fs-kpi-grid-5, .fs-kpi-grid-4 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
            .block-container {{ padding-left: 1rem; padding-right: 1rem; }}
        }}
        @media (max-width: 560px) {{
            .fs-kpi-grid-5, .fs-kpi-grid-4 {{ grid-template-columns: 1fr; }}
            .fs-title {{ font-size: 1.32rem; }}
            .fs-kpi-value {{ font-size: 1.34rem; }}
        }}
        {light_overrides}
    </style>
    """


def style_plotly(fig: go.Figure, theme_mode: str = "dark", height: int = 310, title: str = "") -> go.Figure:
    t = get_tokens(theme_mode)
    fig.update_layout(
        title=dict(text=title, font=dict(size=13.5, color=t["text_strong"], family="Inter, sans-serif"), x=0.01) if title else None,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=t["plot_bg"],
        font=dict(color=t["plot_text"], family="Inter, -apple-system, Segoe UI, sans-serif", size=11.5),
        height=height,
        margin=dict(l=16, r=16, t=42 if title else 18, b=20),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=t["plot_text"], size=11)),
        xaxis=dict(gridcolor=t["plot_grid"], zerolinecolor=t["plot_grid"], linecolor=t["border"]),
        yaxis=dict(gridcolor=t["plot_grid"], zerolinecolor=t["plot_grid"], linecolor=t["border"]),
        hoverlabel=dict(
            bgcolor="#0f172a" if theme_mode != "light" else "#ffffff",
            bordercolor=t["border_strong"],
            font=dict(color="#f8fafc" if theme_mode != "light" else "#0f172a", family="Inter, sans-serif"),
        ),
    )
    return fig


def render_badge_html(risk: str) -> str:
    if risk in ("HIGH", "High Risk"):
        return '<span class="fs-badge b-high">HIGH RISK</span>'
    if risk in ("WATCH", "Medium Risk"):
        return '<span class="fs-badge b-watch">MEDIUM · WATCH</span>'
    if risk in ("SETTLED", "Settled"):
        return '<span class="fs-badge b-settled">SETTLED</span>'
    return '<span class="fs-badge b-on">LOW · ON-TRACK</span>'


def render_kpi_grid_html(cards: list[tuple[str, str, str, str, str]], cols: int = 4) -> str:
    """cards: list of (label, value, foot, color_class, icon)."""
    accent_map = {
        "c-red": "linear-gradient(90deg, #ef4444, #f97316)",
        "c-amber": "linear-gradient(90deg, #f59e0b, #fbbf24)",
        "c-green": "linear-gradient(90deg, #10b981, #22d3ee)",
        "c-blue": "linear-gradient(90deg, #3b82f6, #22d3ee)",
        "c-cyan": "linear-gradient(90deg, #06b6d4, #3b82f6)",
    }
    grid_cls = "fs-kpi-grid-5" if cols == 5 else "fs-kpi-grid-4"
    items = []
    for label, value, foot, color, icon in cards:
        line = accent_map.get(color, "linear-gradient(90deg, #3b82f6, #22d3ee)")
        items.append(
            f'<div class="fs-kpi" style="--accent-line:{line};">'
            f'<div class="fs-kpi-head"><span class="fs-kpi-label">{esc(label)}</span><span class="fs-kpi-icon">{icon}</span></div>'
            f'<div class="fs-kpi-value {color}">{esc(value)}</div>'
            f'<div class="fs-kpi-foot">{esc(foot)}</div>'
            f'</div>'
        )
    return f'<div class="{grid_cls}">{"".join(items)}</div>'
