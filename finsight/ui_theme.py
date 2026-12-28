"""Dark slate/navy V2.0.0 design helpers for FinSight RiskTag."""

from __future__ import annotations

import html
from typing import Any

import plotly.graph_objects as go

PALETTE: dict[str, str] = {
    "canvas": "#0B1220",
    "surface": "#111B2E",
    "sidebar": "#070D19",
    "soft": "rgba(31, 46, 74, 0.45)",
    "border": "#1F2E4A",
    "border_strong": "#2D4268",
    "text": "#F8FAFC",
    "text_muted": "#94A3B8",
    "text_dim": "#64748B",
    "primary": "#3B82F6",
    "primary_hover": "#2563EB",
    "primary_light": "#60A5FA",
    "primary_soft": "rgba(59, 130, 246, 0.14)",
    "primary_border": "rgba(59, 130, 246, 0.36)",
    "red": "#EF4444",
    "red_text": "#F87171",
    "red_bg": "rgba(239, 68, 68, 0.14)",
    "red_border": "rgba(239, 68, 68, 0.36)",
    "amber": "#F59E0B",
    "amber_text": "#FBBF24",
    "amber_bg": "rgba(245, 158, 11, 0.14)",
    "amber_border": "rgba(245, 158, 11, 0.36)",
    "green": "#10B981",
    "green_text": "#34D399",
    "green_bg": "rgba(16, 185, 129, 0.14)",
    "green_border": "rgba(16, 185, 129, 0.36)",
}


def get_tokens(_theme_mode: str = "dark") -> dict[str, str]:
    """Return the active dark slate/navy V2.0.0 design tokens."""
    return PALETTE


def esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""))


def build_css(_theme_mode: str = "dark") -> str:
    """Minimal CSS for hidden radio dots, pinned sidebar reset, non-truncating KPIs, and dark cards."""
    t = PALETTE
    return f"""
    <style>
        .block-container {{
            max-width: 1380px;
        }}

        /* Sidebar: clean vertical nav without circular radio dots + pinned bottom area */
        [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
            display: flex;
            flex-direction: column;
            min-height: calc(100vh - 3rem);
        }}
        [data-testid="stSidebar"] [role="radiogroup"] {{
            gap: 0.22rem;
        }}
        [data-testid="stSidebar"] [role="radiogroup"] label {{
            border-radius: 8px;
            padding: 0.5rem 0.72rem;
            border: 1px solid transparent;
            cursor: pointer;
            margin: 0 !important;
            transition: background 0.14s ease, border-color 0.14s ease;
        }}
        [data-testid="stSidebar"] [role="radiogroup"] label:hover {{
            background: rgba(59, 130, 246, 0.14);
            border-color: rgba(59, 130, 246, 0.26);
        }}
        [data-testid="stSidebar"] [role="radiogroup"] label[data-checked="true"],
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
            background: {t['primary']};
            border-color: {t['primary']};
        }}
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p,
        [data-testid="stSidebar"] [role="radiogroup"] label[data-checked="true"] p {{
            color: #FFFFFF !important;
            font-weight: 600;
        }}
        [data-testid="stSidebar"] [role="radiogroup"] label > div:first-child,
        [data-testid="stSidebar"] [data-baseweb="radio"] > div:first-child,
        [data-testid="stSidebar"] [role="radiogroup"] input[type="radio"] {{
            display: none !important;
        }}
        .fs-brand {{
            display: flex;
            align-items: center;
            gap: 0.65rem;
            padding: 0.15rem 0 0.85rem 0;
            margin-bottom: 0.75rem;
            border-bottom: 1px solid {t['border']};
        }}
        .fs-logo-mark {{
            width: 34px;
            height: 34px;
            border-radius: 8px;
            background: {t['primary']};
            color: #FFFFFF;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 700;
            font-size: 0.95rem;
            flex-shrink: 0;
        }}
        .fs-brand-name {{
            font-size: 1.05rem;
            font-weight: 700;
            color: {t['text']};
            line-height: 1.15;
        }}
        .fs-brand-tag {{
            font-size: 0.68rem;
            color: {t['primary_light']};
            letter-spacing: 0.12em;
            text-transform: uppercase;
            margin-top: 0.1rem;
            font-weight: 600;
        }}
        .fs-side-spacer {{
            flex: 1 1 auto;
            min-height: 1.5rem;
        }}
        .fs-side-footer {{
            border-top: 1px solid {t['border']};
            padding-top: 0.75rem;
            margin-top: 0.5rem;
        }}

        /* Page Title & Subtitle Header */
        .fs-page-header {{
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            flex-wrap: wrap;
            gap: 0.75rem;
            padding-bottom: 0.8rem;
            margin-bottom: 1rem;
            border-bottom: 1px solid {t['border']};
        }}
        .fs-page-title {{
            font-size: 1.5rem;
            font-weight: 700;
            color: {t['text']};
            margin: 0;
            letter-spacing: -0.02em;
            line-height: 1.2;
        }}
        .fs-page-subtitle {{
            font-size: 0.86rem;
            color: {t['text_muted']};
            margin: 0.22rem 0 0 0;
            line-height: 1.4;
        }}

        /* Non-truncating Responsive 3- & 4-Column KPI Grids */
        .fs-kpi-grid-4 {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.85rem;
            margin-bottom: 1rem;
        }}
        .fs-kpi-grid-3 {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.72rem;
            margin-bottom: 0.9rem;
        }}
        .fs-kpi {{
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 10px;
            padding: 0.9rem 1rem;
            min-width: 0;
        }}
        .fs-kpi-label {{
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {t['text_muted']};
            line-height: 1.3;
        }}
        .fs-kpi-value {{
            font-size: clamp(1.12rem, 1.55vw, 1.45rem);
            font-weight: 700;
            color: {t['text']};
            margin-top: 0.35rem;
            font-variant-numeric: tabular-nums;
            line-height: 1.2;
            white-space: normal;
            overflow: visible;
            text-overflow: clip;
        }}
        .fs-kpi-foot {{
            font-size: 0.76rem;
            color: {t['text_dim']};
            margin-top: 0.28rem;
            line-height: 1.35;
            white-space: normal;
            overflow: visible;
        }}
        .c-red {{ color: {t['red_text']} !important; }}
        .c-amber {{ color: {t['amber_text']} !important; }}
        .c-green {{ color: {t['green_text']} !important; }}
        .c-sage, .c-blue {{ color: {t['primary_light']} !important; }}

        /* Subtle Cards & Sync Banner */
        .fs-card {{
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 10px;
            padding: 0.95rem 1.05rem;
            margin-bottom: 0.85rem;
        }}
        .fs-card h3 {{
            margin: 0 0 0.35rem 0;
            font-size: 0.98rem;
            font-weight: 650;
            color: {t['text']};
        }}
        .fs-card p {{
            margin: 0;
            font-size: 0.84rem;
            color: {t['text_muted']};
            line-height: 1.45;
        }}
        .fs-sync-banner {{
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-left: 4px solid {t['primary']};
            border-radius: 8px;
            padding: 0.65rem 0.95rem;
            font-size: 0.84rem;
            color: {t['text']};
            margin-bottom: 0.95rem;
        }}

        /* Status Badges */
        .fs-badge {{
            display: inline-flex;
            align-items: center;
            padding: 0.2rem 0.58rem;
            border-radius: 999px;
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.03em;
            white-space: nowrap;
        }}
        .b-high {{ background: {t['red_bg']}; color: {t['red_text']}; border: 1px solid {t['red_border']}; }}
        .b-watch {{ background: {t['amber_bg']}; color: {t['amber_text']}; border: 1px solid {t['amber_border']}; }}
        .b-on {{ background: {t['green_bg']}; color: {t['green_text']}; border: 1px solid {t['green_border']}; }}
        .b-settled {{ background: {t['primary_soft']}; color: {t['primary_light']}; border: 1px solid {t['primary_border']}; }}

        .fs-pill {{
            display: inline-flex;
            align-items: center;
            padding: 0.24rem 0.66rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
            background: {t['primary_soft']};
            color: {t['primary_light']};
            border: 1px solid {t['primary_border']};
            white-space: nowrap;
        }}

        /* Feedback Rating & Summary Styling */
        .st-key-fb_stars [data-testid="stFeedback"] button[aria-pressed="true"],
        .st-key-fb_stars [data-testid="stFeedback"] svg {{
            color: {t['amber']} !important;
        }}
        .fs-star-readout {{
            font-size: 0.86rem;
            color: {t['text_muted']};
            margin-top: 0.2rem;
            margin-bottom: 0.65rem;
        }}
        .fs-star-gold {{
            color: {t['amber']};
            letter-spacing: 0.06em;
        }}
        .fs-dist-row {{
            display: grid;
            grid-template-columns: 44px 1fr 68px;
            align-items: center;
            gap: 0.6rem;
            margin-bottom: 0.45rem;
            font-size: 0.82rem;
            color: {t['text']};
        }}
        .fs-dist-track {{
            height: 9px;
            background: {t['border']};
            border-radius: 999px;
            overflow: hidden;
        }}
        .fs-dist-fill {{
            height: 100%;
            background: {t['primary']};
            border-radius: 999px;
        }}
        .fs-dist-pct {{
            text-align: right;
            font-variant-numeric: tabular-nums;
            color: {t['text_muted']};
            font-size: 0.78rem;
        }}
        .fs-fb-comment {{
            background: rgba(11, 18, 32, 0.55);
            border: 1px solid {t['border']};
            border-radius: 8px;
            padding: 0.65rem 0.8rem;
            margin-bottom: 0.5rem;
        }}
        .fs-fb-meta {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.4rem;
            font-size: 0.75rem;
            color: {t['text_muted']};
            margin-bottom: 0.28rem;
        }}
        .fs-fb-text {{
            font-size: 0.83rem;
            color: {t['text']};
            line-height: 1.4;
        }}

        footer {{ visibility: hidden; }}
        #MainMenu {{ visibility: hidden; }}

        @media (max-width: 1024px) {{
            .fs-kpi-grid-4 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
        }}
        @media (max-width: 560px) {{
            .fs-kpi-grid-4, .fs-kpi-grid-3 {{ grid-template-columns: 1fr; }}
            .fs-page-title {{ font-size: 1.28rem; }}
        }}
    </style>
    """


def style_plotly(
    fig: go.Figure,
    theme_mode: str = "dark",
    height: int = 280,
    title: str = "",
) -> go.Figure:
    del theme_mode
    t = PALETTE
    fig.update_layout(
        title=dict(text=title, font=dict(size=13.5, color=t["text"], family="Inter, sans-serif"), x=0.01) if title else None,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#CBD5E1", family="Inter, -apple-system, Segoe UI, sans-serif", size=11.5),
        height=height,
        margin=dict(l=14, r=14, t=40 if title else 16, b=18),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#CBD5E1", size=11)),
        xaxis=dict(
            gridcolor="rgba(148, 163, 184, 0.12)",
            zerolinecolor=t["border"],
            linecolor=t["border"],
            tickfont=dict(color="#CBD5E1"),
            title_font=dict(color="#E2E8F0"),
        ),
        yaxis=dict(
            gridcolor="rgba(148, 163, 184, 0.12)",
            zerolinecolor=t["border"],
            linecolor=t["border"],
            tickfont=dict(color="#CBD5E1"),
            title_font=dict(color="#E2E8F0"),
        ),
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor=t["border_strong"],
            font=dict(color=t["text"], family="Inter, sans-serif"),
        ),
    )
    return fig


def render_badge_html(risk: str, *, partial_paid: bool = False) -> str:
    if risk in ("HIGH", "High Risk"):
        return '<span class="fs-badge b-high">HIGH RISK</span>'
    if risk in ("WATCH", "Medium Risk"):
        label = "WATCH • PARTIAL PAID" if partial_paid else "WATCH"
        return f'<span class="fs-badge b-watch">{label}</span>'
    if risk in ("SETTLED", "Settled"):
        return '<span class="fs-badge b-settled">SETTLED</span>'
    return '<span class="fs-badge b-on">ON-TRACK</span>'


def render_kpi_grid_html(cards: list[tuple[str, str, str, str]], cols: int = 4) -> str:
    """Render a non-truncating KPI grid. cards: list of (label, value, foot, color_class)."""
    grid_cls = "fs-kpi-grid-3" if cols == 3 else "fs-kpi-grid-4"
    items = []
    for card in cards:
        label, value, foot, color = card[:4]
        items.append(
            f'<div class="fs-kpi">'
            f'<div class="fs-kpi-label">{esc(label)}</div>'
            f'<div class="fs-kpi-value {esc(color)}">{esc(value)}</div>'
            f'<div class="fs-kpi-foot">{esc(foot)}</div>'
            f'</div>'
        )
    return f'<div class="{grid_cls}">{"".join(items)}</div>'
