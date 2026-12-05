"""Visual design system: colours, CSS, small HTML helpers and Plotly styling."""
from __future__ import annotations

from html import escape

import plotly.graph_objects as go

C = {
    # Neutral slate tints sit correctly on Streamlit's light OR dark background (which we never override).
    "bg": "transparent", "card": "rgba(100,116,139,0.08)", "border": "rgba(100,116,139,0.30)",
    "text": "inherit", "muted": "#64748B", "grid": "rgba(100,116,139,0.16)",
    # Refined cool palette: one primary blue, an indigo and cyan accent, and restrained status colours.
    "accent": "#2563EB", "indigo": "#4F46E5", "cyan": "#0891B2",
    "fraud": "#E11D48", "legit": "#059669", "medium": "#D97706",
}
RISK_COLOR = {"Low": C["legit"], "Medium": C["medium"], "High": C["fraud"]}
CLASS_COLOR = {"Predicted fraud": C["fraud"], "Predicted legitimate": C["legit"]}
FONT = "'Poppins', 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif"

# Poppins is loaded from Google Fonts; the stack above is the fallback if it cannot be reached.
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');

/* Typography: Poppins everywhere except icon glyphs */
html, body, .stApp,
.stApp :is(p, div, label, li, h1, h2, h3, h4, h5, h6, a, th, td, button, input, textarea, select, small, strong, b, code):not([class*="material" i]):not([data-testid*="Icon"]),
.stApp span:not([class*="material" i]):not([data-testid*="Icon"]) {{ font-family: {FONT} !important; }}
.stApp {{ -webkit-font-smoothing: antialiased; letter-spacing: -0.003em; }}
.block-container {{ padding-top: 4rem; max-width: 1400px; }}
h1, h2, h3 {{ letter-spacing: -0.02em; font-weight: 600; }}
h1 {{ font-size: 1.6rem !important; }} h2 {{ font-size: 1.15rem !important; }} h3 {{ font-size: 1rem !important; }}
[data-testid="stSubheader"] h3, .stApp h3 {{ position: relative; padding-left: 12px; }}
.stApp h3::before {{ content: ""; position: absolute; left: 0; top: 18%; bottom: 18%; width: 3px; border-radius: 3px;
        background: linear-gradient(180deg, {C['accent']}, {C['cyan']}); }}

/* Sidebar */
[data-testid="stSidebar"] {{ border-right: 1px solid {C['border']}; }}
.brand {{ font-weight: 700; font-size: 1.15rem; letter-spacing: .14em; }}
.brand span {{ background: linear-gradient(90deg, {C['accent']}, {C['cyan']}); -webkit-background-clip: text;
        background-clip: text; color: transparent; }}
[data-testid="stSidebar"] [role="radiogroup"] label {{ padding: 6px 10px; border-radius: 8px; transition: background .15s ease; }}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: rgba(37,99,235,.08); }}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{ background: rgba(37,99,235,.12); font-weight: 500; }}

/* Headings and text */
.subtle {{ color: {C['muted']}; font-size: .82rem; font-weight: 400; }}
.page-head {{ margin-bottom: 1.1rem; padding-bottom: .8rem; border-bottom: 1px solid {C['border']}; }}
.page-head .t {{ font-size: 1.55rem; font-weight: 600; letter-spacing: -0.025em; line-height: 1.35; }}

/* KPI cards */
.kpi {{ position: relative; overflow: hidden; background: linear-gradient(150deg, rgba(37,99,235,.07), rgba(100,116,139,.05) 60%);
        border: 1px solid {C['border']}; border-radius: 14px; padding: 16px 18px; min-height: 126px;
        box-shadow: 0 1px 2px rgba(15,23,42,.06), 0 8px 24px -12px rgba(15,23,42,.18);
        transition: transform .18s ease, box-shadow .18s ease; }}
.kpi:hover {{ transform: translateY(-2px); box-shadow: 0 2px 4px rgba(15,23,42,.08), 0 14px 28px -12px rgba(37,99,235,.28); }}
.kpi::before {{ content: ""; position: absolute; left: 0; top: 0; right: 0; height: 3px;
        background: linear-gradient(90deg, {C['muted']}55, transparent); }}
.kpi:has(.tag.model)::before {{ background: linear-gradient(90deg, {C['accent']}, {C['cyan']}); }}
.kpi .tag {{ font-size: .62rem; letter-spacing: .14em; font-weight: 600; color: {C['muted']}; }}
.kpi .tag.model {{ color: {C['accent']}; }}
.kpi .lbl {{ font-size: .73rem; line-height: 1.35; min-height: 2.7em; color: {C['muted']}; margin-top: 3px; font-weight: 400; }}
.kpi .val {{ font-size: 1.55rem; font-weight: 600; margin-top: 6px; letter-spacing: -0.02em; font-variant-numeric: tabular-nums; }}
.kpi .val.fraud {{ color: {C['fraud']}; }} .kpi .val.legit {{ color: {C['legit']}; }}

/* Badges, result and note panels */
.badge {{ display: inline-block; padding: 3px 12px; border-radius: 999px; font-size: .74rem; font-weight: 500;
        letter-spacing: .02em; border: 1px solid; }}
.result {{ background: linear-gradient(135deg, rgba(100,116,139,.10), rgba(100,116,139,.04)); border: 1px solid {C['border']};
        border-left-width: 4px; border-radius: 14px; padding: 18px 20px; box-shadow: 0 8px 24px -14px rgba(15,23,42,.25); }}
.result .big {{ font-size: 1.4rem; font-weight: 600; letter-spacing: -0.02em; }}
.note {{ background: rgba(37,99,235,.05); border: 1px solid rgba(37,99,235,.22); border-radius: 10px; padding: 11px 15px;
        color: {C['muted']}; font-size: .8rem; line-height: 1.55; }}
.note.warn {{ background: rgba(217,119,6,.07); border-color: rgba(217,119,6,.35); }}

/* Native components */
div[data-testid="stDataFrame"] {{ border: 1px solid {C['border']}; border-radius: 12px; overflow: hidden;
        box-shadow: 0 8px 24px -16px rgba(15,23,42,.22); }}
[data-testid="stBaseButton-primary"], [data-testid="stFormSubmitButton"] button, [data-testid="stDownloadButton"] button[kind="primary"] {{
        background: linear-gradient(135deg, {C['accent']}, {C['indigo']}); border: none; color: #fff; font-weight: 500;
        border-radius: 10px; letter-spacing: .01em; box-shadow: 0 6px 16px -8px rgba(37,99,235,.6);
        transition: transform .15s ease, box-shadow .15s ease, filter .15s ease; }}
[data-testid="stBaseButton-primary"]:hover, [data-testid="stFormSubmitButton"] button:hover {{
        filter: brightness(1.08); transform: translateY(-1px); box-shadow: 0 10px 20px -8px rgba(37,99,235,.7); color: #fff; }}
[data-testid="stBaseButton-secondary"], [data-testid="stDownloadButton"] button {{ border-radius: 10px; font-weight: 500;
        border-color: {C['border']}; }}
[data-testid="stBaseButton-secondary"]:hover, [data-testid="stDownloadButton"] button:hover {{ border-color: {C['accent']}; color: {C['accent']}; }}
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="base-input"] {{ border-radius: 10px !important; }}
button[data-baseweb="tab"] {{ font-weight: 500; }}
button[data-baseweb="tab"][aria-selected="true"] {{ color: {C['accent']}; }}
[data-baseweb="tab-highlight"] {{ background: linear-gradient(90deg, {C['accent']}, {C['cyan']}) !important; height: 3px !important; border-radius: 3px; }}
[data-testid="stExpander"] details {{ border: 1px solid {C['border']}; border-radius: 12px; }}
[data-testid="stMetric"] {{ background: rgba(100,116,139,.06); border: 1px solid {C['border']}; border-radius: 12px; padding: 10px 14px; }}
[data-testid="stMetricValue"] {{ font-weight: 600; letter-spacing: -0.02em; }}
[data-testid="stAlert"] {{ border-radius: 12px; }}
</style>
"""


def kpi(label: str, value: str, scope: str, tone: str = "") -> str:
    """scope is 'DATASET' or 'MODEL' so statistics and predictions are never conflated."""
    cls = "tag model" if scope == "MODEL" else "tag"
    return (f'<div class="kpi"><div class="{cls}">{escape(scope)}</div><div class="lbl">{escape(label)}</div>'
            f'<div class="val {tone}">{escape(value)}</div></div>')


def badge(text: str, color: str) -> str:
    return (f'<span class="badge" style="color:{color};border-color:{color};background:{color}22">'
            f'{escape(text)}</span>')


def note(text: str, warn: bool = False) -> str:
    return f'<div class="note{" warn" if warn else ""}">{escape(text)}</div>'


def style_fig(fig: go.Figure, height: int = 330) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Poppins, Inter, Segoe UI, sans-serif", size=12),
        title=dict(font=dict(size=14, family="Poppins, Inter, sans-serif"), x=0.0),
        hoverlabel=dict(font=dict(family="Poppins, Inter, sans-serif", size=12)), bargap=0.25, legend=dict(title=None, orientation="h", y=-0.2),
        colorway=[C["accent"], C["fraud"], C["legit"], C["medium"], C["cyan"], C["indigo"]],
    )
    fig.update_xaxes(gridcolor=C["grid"], zerolinecolor=C["grid"], linecolor=C["border"])
    fig.update_yaxes(gridcolor=C["grid"], zerolinecolor=C["grid"], linecolor=C["border"])
    try:  # rounded bar corners where supported (plotly >= 6)
        fig.update_layout(barcornerradius=5)
    except Exception:  # noqa: BLE001 - purely cosmetic
        pass
    return fig