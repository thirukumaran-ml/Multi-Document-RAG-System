"""Shared visual design system for the Streamlit app and the monitoring page.

Presentation only: this module imports no backend code. All CSS is static, and text that
comes from users, documents or the model is never placed into unsafe HTML.
"""
from __future__ import annotations

import html
import inspect
from functools import lru_cache

import streamlit as st

APP_NAME = "Agentic RAG with Evaluation, Guardrails and Monitoring"
AUTHOR = "Thirukumaran T G"

# Obsidian, indigo & smoky-violet palette (also set in .streamlit/config.toml).
ACCENT = "#A69ACB"
CYAN = "#7DD3FC"
VIOLET = "#8B74BD"
MUTED = "#9B96B0"

CSS = """
:root{
  --obsidian:#09090D; --charcoal:#14141D; --indigo:#24243D; --violet:#42325F; --lavender:#A69ACB;
  --surface:rgba(20,20,29,0.74); --surface-2:rgba(36,36,61,0.52);
  --border:rgba(166,154,203,0.16); --border-hover:rgba(166,154,203,0.38);
  --text:#F1EFF7; --muted:#9B96B0;
  --ok:#34D399; --warn:#FBBF24; --info:#A69ACB; --danger:#F87171;
}
.stApp{
  background-color: var(--obsidian);
  background-image:
    radial-gradient(62% 48% at 28% -6%, rgba(66,50,95,.42) 0%, rgba(36,36,61,.18) 42%, transparent 74%),
    radial-gradient(48% 42% at 88% 82%, rgba(36,36,61,.38) 0%, rgba(20,20,29,.14) 48%, transparent 75%),
    radial-gradient(36% 28% at 72% 18%, rgba(166,154,203,.07) 0%, transparent 70%),
    linear-gradient(155deg, #09090D 0%, #101018 48%, #09090D 100%);
  background-attachment: fixed;
  color: var(--text);
}
header[data-testid="stHeader"]{ background: transparent; }
footer{ visibility: hidden; }
[data-testid="stMainBlockContainer"], .block-container{
  max-width: __MAX_WIDTH__px; padding-top: 1.5rem; padding-bottom: 5.5rem;
}

/* Sidebar */
[data-testid="stSidebar"]{
  background: linear-gradient(180deg, #0D0D14 0%, #09090D 60%, #11101C 100%);
  border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]{
  border-radius: 10px; padding: .42rem .75rem; margin-bottom: .2rem;
  border: 1px solid transparent; transition: background .15s ease, border-color .15s ease;
}
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]:hover{
  background: var(--surface-2); border-color: var(--border);
}
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"][aria-current="page"]{
  background: rgba(66,50,95,.34); border-color: rgba(166,154,203,.32);
}
.side-label{
  font-size:.74rem; font-weight:600; text-transform:uppercase; letter-spacing:.08em;
  color: var(--muted); margin: 1.25rem 0 .45rem;
}
.side-label:first-child{ margin-top:.15rem; }
.kv{
  display:flex; justify-content:space-between; gap:.75rem; font-size:.82rem; padding:.34rem 0;
  border-bottom:1px solid rgba(166,154,203,.12);
}
.kv span:first-child{ color: var(--muted); white-space:nowrap; }
.kv span:last-child{ color: var(--text); text-align:right; overflow-wrap:anywhere; }

/* Sidebar query allowance */
.quota-card{
  border:1px solid var(--border); border-radius:12px; padding:.7rem .85rem; margin:.75rem 0 .35rem;
  background: linear-gradient(145deg, rgba(20,20,29,.82) 0%, rgba(36,36,61,.45) 100%);
}
.quota-head{
  display:flex; justify-content:space-between; align-items:baseline; gap:.5rem; margin-bottom:.45rem;
}
.quota-label{ font-size:.76rem; font-weight:600; color: var(--muted); text-transform:uppercase; letter-spacing:.06em; }
.quota-val{ font-size:.86rem; font-weight:650; color: var(--text); }
.quota-track{
  width:100%; height:6px; border-radius:999px; background: rgba(166,154,203,.16); overflow:hidden;
}
.quota-fill{
  height:100%; border-radius:999px;
  background: linear-gradient(90deg, #8B74BD 0%, #A69ACB 100%);
  transition: width .2s ease;
}
.quota-fill.low{ background: linear-gradient(90deg, #D97706 0%, #FBBF24 100%); }
.quota-fill.empty{ background: var(--danger); }

/* Header */
.app-header{
  display:flex; justify-content:space-between; align-items:flex-start; gap:1rem 1.5rem; flex-wrap:wrap;
  padding-bottom:1.15rem; margin-bottom:1.35rem; border-bottom:1px solid var(--border);
}
.app-eyebrow{
  font-size:.74rem; font-weight:600; text-transform:uppercase; letter-spacing:.1em;
  color: var(--lavender); margin-bottom:.35rem;
}
.app-title{
  font-size: clamp(1.28rem, 2.1vw, 1.68rem); font-weight:650; letter-spacing:-.02em;
  line-height:1.22; color: var(--text); max-width:34ch;
}
.app-sub{ color: var(--muted); font-size:.93rem; line-height:1.5; margin-top:.4rem; max-width:64ch; }
.pills{ display:flex; gap:.5rem; flex-wrap:wrap; align-items:center; padding-top:.15rem; }
.pill{
  display:inline-flex; align-items:center; gap:.45rem; padding:.3rem .78rem;
  border:1px solid var(--border); border-radius:999px; font-size:.79rem;
  background: var(--surface); color: var(--text);
}
.pill .dot{ width:.48rem; height:.48rem; border-radius:50%; background: var(--muted); }
.pill.ok .dot{ background: var(--ok); } .pill.warn .dot{ background: var(--warn); }
.pill.info .dot{ background: var(--info); } .pill.violet .dot{ background: #8B74BD; }

/* Empty state */
.empty{
  border:1px solid var(--border); border-radius:18px; padding:1.75rem 1.65rem;
  background: linear-gradient(145deg, rgba(20,20,29,.84) 0%, rgba(36,36,61,.36) 100%);
  box-shadow: 0 12px 32px rgba(0,0,0,.32);
}
.empty-title{ font-size:1.12rem; font-weight:600; color: var(--text); margin-bottom:.3rem; }
.empty-body{ color: var(--muted); font-size:.92rem; line-height:1.5; margin-bottom:1.2rem; max-width:62ch; }
.steps{ display:grid; grid-template-columns:repeat(3, 1fr); gap:.85rem; }
.step{
  border:1px solid var(--border); border-radius:12px; padding:.9rem 1rem;
  background: rgba(9,9,13,.56); font-size:.88rem; line-height:1.45; color: var(--muted);
}
.step b{ display:block; color: var(--lavender); font-weight:600; margin-bottom:.25rem; }

/* Buttons: lightweight pointer transitions only */
.stButton > button{
  border-radius:10px; border:1px solid var(--border); background: var(--surface); color: var(--text);
  transition: border-color .15s ease, background .15s ease, transform .15s ease;
}
.stButton > button:hover{ border-color: var(--border-hover); background: var(--surface-2); transform: translateY(-1px); }
.stButton > button:focus-visible{ outline: 2px solid var(--lavender); outline-offset: 2px; }
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"]{
  background: var(--lavender); border-color: var(--lavender); color:#09090D; font-weight:600;
}
.stButton > button[kind="primary"]:hover, .stButton > button[data-testid="stBaseButton-primary"]:hover{
  background:#BEB4DC; border-color:#BEB4DC; color:#09090D;
}

/* Cards, metrics, expanders, inputs */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]){
  border-color: var(--border); border-radius:14px; background: var(--surface);
  box-shadow: 0 8px 24px rgba(0,0,0,.24);
}
[data-testid="stMetric"]{
  background: var(--surface); border:1px solid var(--border); border-radius:14px;
  padding:.8rem 1rem; box-shadow: 0 6px 18px rgba(0,0,0,.22);
}
[data-testid="stMetricLabel"]{ color: var(--muted); font-size:.82rem; }
[data-testid="stMetricValue"]{ font-size:1.48rem; font-weight:650; color: var(--text); letter-spacing:-.01em; }
[data-testid="stExpander"]{
  border:1px solid var(--border); border-radius:12px; background: var(--surface); overflow:hidden;
}
[data-testid="stExpander"] summary{ transition: color .15s ease; }
[data-testid="stExpander"] summary:hover{ color: var(--lavender); }
[data-testid="stAlert"]{ border-radius:12px; }
[data-testid="stFileUploaderDropzone"]{
  border:1px dashed var(--border); border-radius:12px; background: var(--surface);
  transition: border-color .15s ease;
}
[data-testid="stFileUploaderDropzone"]:hover{ border-color: var(--lavender); }
[data-testid="stText"]{ font-family: inherit; white-space: pre-wrap; overflow-wrap: anywhere; font-size:.88rem; }
[data-testid="stHeading"] h3{ font-size:1.05rem; font-weight:600; letter-spacing:-.01em; }
[data-baseweb="select"] > div, [data-baseweb="input"] > div{
  background: var(--surface); border-color: var(--border); border-radius:10px;
}

/* Chat */
[data-testid="stChatMessage"]{
  background: var(--surface); border:1px solid var(--border); border-radius:16px;
  padding:1rem 1.2rem; margin-bottom:.85rem; box-shadow: 0 6px 20px rgba(0,0,0,.22);
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"], [data-testid="chatAvatarIcon-user"]){
  background: rgba(66,50,95,.22); border-color: rgba(166,154,203,.30);
}
[data-testid="stChatInput"]{
  border-radius:14px; border:1px solid rgba(166,154,203,.24); background: rgba(20,20,29,.88);
}
[data-testid="stChatInput"]:focus-within{
  border-color: var(--lavender); box-shadow: 0 0 0 3px rgba(166,154,203,.18);
}

/* Footer */
.app-footer{
  margin-top:3rem; padding-top:1.1rem; border-top:1px solid var(--border); text-align:center;
  color: var(--muted); font-size:.8rem; letter-spacing:.01em;
}
.app-footer span{ color: var(--text); opacity:.88; font-weight:500; }

@media (max-width: 768px){
  [data-testid="stMainBlockContainer"], .block-container{ padding-left:1rem; padding-right:1rem; }
  .steps{ grid-template-columns:1fr; }
}
@media (prefers-reduced-motion: reduce){
  .stButton > button, [data-testid="stExpander"] summary,
  [data-testid="stFileUploaderDropzone"], [data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]{ transition:none; }
  .stButton > button:hover{ transform:none; }
}
"""


def _version() -> tuple[int, int]:
    try:
        major, minor = st.__version__.split(".")[:2]
        return int(major), int(minor)
    except Exception:  # noqa: BLE001
        return (0, 0)


_V = _version()
SUPPORTS_ICONS = _V >= (1, 37)
SUPPORTS_BORDER = _V >= (1, 29)


def apply_theme(max_width: int = 1100) -> None:
    """Inject the shared stylesheet. Call once per page, right after st.set_page_config."""
    st.markdown(f"<style>{CSS.replace('__MAX_WIDTH__', str(int(max_width)))}</style>", unsafe_allow_html=True)


def page_icon() -> str | None:
    return ":material/description:" if SUPPORTS_ICONS else None


def icon(name: str) -> dict:
    """Keyword arguments that give a button a Material icon (empty on old Streamlit)."""
    return {"icon": f":material/{name}:"} if SUPPORTS_ICONS else {}


def avatar(name: str) -> dict:
    """Keyword arguments for st.chat_message avatars (empty on old Streamlit)."""
    return {"avatar": f":material/{name}:"} if SUPPORTS_ICONS else {}


@lru_cache(maxsize=32)
def _fit_args(fn) -> tuple[tuple[str, object], ...]:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return ()
    if _V >= (1, 50) and "width" in params:
        return (("width", "stretch"),)
    if "use_container_width" in params:
        return (("use_container_width", True),)
    return ()


def fit(fn) -> dict:
    """Full-width keyword arguments for a Streamlit element, across API versions."""
    try:
        return dict(_fit_args(fn))
    except TypeError:
        return {}


def card():
    """A bordered container (plain container on very old Streamlit)."""
    return st.container(border=True) if SUPPORTS_BORDER else st.container()


def render_nav() -> None:
    """Render sidebar page navigation with a clear Chat label instead of 'app'."""
    section_label("Navigation")
    st.page_link("app.py", label="Chat", **icon("chat"))
    st.page_link("pages/1_Monitoring.py", label="Monitoring", **icon("monitoring"))


def render_query_allowance(remaining: int, total: int) -> None:
    """Render a compact public-demo query allowance card with a themed progress bar."""
    safe_total = max(1, int(total))
    safe_rem = max(0, min(int(remaining), safe_total))
    pct = round((safe_rem / safe_total) * 100)
    tone = " empty" if safe_rem == 0 else (" low" if safe_rem <= 2 else "")
    st.markdown(
        '<div class="quota-card">'
        '<div class="quota-head">'
        '<span class="quota-label">Demo queries left</span>'
        f'<span class="quota-val">{safe_rem} / {safe_total}</span>'
        '</div>'
        f'<div class="quota-track"><div class="quota-fill{tone}" style="width:{pct}%;"></div></div>'
        '</div>',
        unsafe_allow_html=True,
    )


def section_label(text: str) -> None:
    st.markdown(f'<div class="side-label">{html.escape(text)}</div>', unsafe_allow_html=True)


def kv_row(label: str, value: str) -> None:
    """Label/value row. Use only for values that come from settings, never from users."""
    st.markdown(
        f'<div class="kv"><span>{html.escape(label)}</span><span>{html.escape(str(value))}</span></div>',
        unsafe_allow_html=True,
    )


def render_header(
    title: str,
    description: str,
    pills: list[tuple[str, str]],
    eyebrow: str | None = None,
) -> None:
    """Page header. `pills` is a list of (label, tone) with tone in ok, warn, info, violet, muted."""
    pill_html = "".join(
        f'<span class="pill {html.escape(tone)}"><span class="dot"></span>{html.escape(label)}</span>'
        for label, tone in pills
    )
    eyebrow_html = f'<div class="app-eyebrow">{html.escape(eyebrow)}</div>' if eyebrow else ""
    st.markdown(
        f'<div class="app-header"><div>{eyebrow_html}'
        f'<div class="app-title" role="heading" aria-level="1">{html.escape(title)}</div>'
        f'<div class="app-sub">{html.escape(description)}</div></div>'
        f'<div class="pills">{pill_html}</div></div>',
        unsafe_allow_html=True,
    )


def empty_state(title: str, body: str, steps: list[tuple[str, str]]) -> None:
    """Empty-state card. `steps` is a list of (heading, text); the steps are an actual sequence."""
    step_html = "".join(
        f'<div class="step"><b>{i}. {html.escape(h)}</b>{html.escape(t)}</div>'
        for i, (h, t) in enumerate(steps, 1)
    )
    st.markdown(
        f'<div class="empty"><div class="empty-title">{html.escape(title)}</div>'
        f'<div class="empty-body">{html.escape(body)}</div><div class="steps">{step_html}</div></div>',
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    st.markdown(
        f'<div class="app-footer">Designed &amp; Developed by <span>{html.escape(AUTHOR)}</span></div>',
        unsafe_allow_html=True,
    )


def mode_scale():
    """Consistent Altair colors for the pipeline field."""
    import altair as alt

    return alt.Scale(domain=["standard", "agentic", "unknown"], range=["#38BDF8", "#A78BFA", "#64748B"])


def token_scale():
    import altair as alt

    return alt.Scale(domain=["Input", "Output"], range=["#2DD4BF", "#F59E0B"])


NODE_BAR_COLOR = "#818CF8"


def style_chart(chart):
    """Apply transparent background and high-contrast dark-theme axis/legend styling."""
    return (
        chart.configure(background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(
            gridColor="rgba(166,154,203,0.12)",
            domainColor="rgba(166,154,203,0.22)",
            tickColor="rgba(166,154,203,0.22)",
            labelColor=MUTED,
            titleColor="#F1EFF7",
        )
        .configure_legend(labelColor="#F1EFF7", titleColor=MUTED)
    )
