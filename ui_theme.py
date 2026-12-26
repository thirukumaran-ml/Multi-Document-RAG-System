"""Shared visual design system for the Streamlit app and the monitoring page.

Presentation only: this module imports no backend code. All CSS is static, and text that
comes from users, documents or the model is never placed into unsafe HTML.
"""
from __future__ import annotations

import html
import inspect
from functools import lru_cache

import streamlit as st

APP_NAME = "Document Intelligence"
AUTHOR = "Thirukumaran T G"

# Palette (also set in .streamlit/config.toml for the native widgets).
ACCENT = "#5B9DFF"
CYAN = "#22D3EE"
VIOLET = "#8B7CFF"
MUTED = "#93A4BF"

CSS = """
:root{
  --bg:#0B1220; --bg-2:#0E1626; --card:#111A2B; --card-2:#16223A; --border:#22304A;
  --text:#E6EDF7; --muted:#93A4BF; --accent:#5B9DFF; --cyan:#22D3EE; --violet:#8B7CFF;
  --ok:#34D399; --warn:#FBBF24; --danger:#F87171;
}
.stApp{
  background: radial-gradient(900px 360px at 50% -140px, rgba(91,157,255,.10), transparent 70%), var(--bg);
  color: var(--text);
}
header[data-testid="stHeader"]{ background: transparent; }
footer{ visibility: hidden; }
[data-testid="stMainBlockContainer"], .block-container{
  max-width: __MAX_WIDTH__px; padding-top: 1.6rem; padding-bottom: 6rem;
}

/* Sidebar */
[data-testid="stSidebar"]{ background: var(--bg-2); border-right: 1px solid var(--border); }
.side-label{ font-size:.82rem; font-weight:600; color: var(--muted); margin: 1.3rem 0 .45rem; }
.side-label:first-child{ margin-top:.2rem; }
.kv{ display:flex; justify-content:space-between; gap:.75rem; font-size:.82rem; padding:.3rem 0;
     border-bottom:1px solid rgba(34,48,74,.7); }
.kv span:first-child{ color: var(--muted); white-space:nowrap; }
.kv span:last-child{ text-align:right; overflow-wrap:anywhere; }

/* Header */
.app-header{ display:flex; justify-content:space-between; align-items:flex-start; gap:1rem; flex-wrap:wrap;
             padding-bottom:1rem; margin-bottom:1.1rem; border-bottom:1px solid var(--border); }
.app-title{ font-size:1.6rem; font-weight:650; letter-spacing:-.015em; line-height:1.2; }
.app-sep{ color: var(--muted); margin:0 .6rem; font-weight:400; }
.app-sub{ color: var(--muted); font-size:.93rem; margin-top:.3rem; max-width:60ch; }
.pills{ display:flex; gap:.5rem; flex-wrap:wrap; }
.pill{ display:inline-flex; align-items:center; gap:.45rem; padding:.28rem .75rem; border:1px solid var(--border);
       border-radius:999px; font-size:.8rem; background: var(--card); color: var(--text); }
.pill .dot{ width:.5rem; height:.5rem; border-radius:50%; background: var(--muted); }
.pill.ok .dot{ background: var(--ok); } .pill.warn .dot{ background: var(--warn); }
.pill.info .dot{ background: var(--accent); } .pill.violet .dot{ background: var(--violet); }

/* Empty state */
.empty{ border:1px dashed var(--border); border-radius:18px; padding:1.8rem 1.6rem; background: var(--card); }
.empty-title{ font-size:1.15rem; font-weight:600; margin-bottom:.25rem; }
.empty-body{ color: var(--muted); font-size:.92rem; margin-bottom:1.1rem; max-width:62ch; }
.steps{ display:grid; grid-template-columns:repeat(3, 1fr); gap:.75rem; }
.step{ border:1px solid var(--border); border-radius:10px; padding:.8rem .95rem; background: var(--bg-2); font-size:.9rem; }
.step b{ display:block; color: var(--cyan); margin-bottom:.2rem; }

/* Buttons: motion only in response to the pointer */
.stButton > button{ border-radius:10px; border:1px solid var(--border); background: var(--card); color: var(--text);
                    transition: border-color .15s ease, background .15s ease, transform .15s ease; }
.stButton > button:hover{ border-color: var(--accent); background: var(--card-2); transform: translateY(-1px); }
.stButton > button:focus-visible{ outline: 2px solid var(--accent); outline-offset: 2px; }
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"]{
  background: var(--accent); border-color: var(--accent); color:#06101F; font-weight:600; }
.stButton > button[kind="primary"]:hover, .stButton > button[data-testid="stBaseButton-primary"]:hover{
  background:#7DB3FF; border-color:#7DB3FF; }

/* Metrics, expanders, alerts, inputs */
[data-testid="stMetric"]{ background: var(--card); border:1px solid var(--border); border-radius:12px; padding:.7rem .9rem; }
[data-testid="stMetricLabel"]{ color: var(--muted); }
[data-testid="stMetricValue"]{ font-size:1.5rem; font-weight:600; }
[data-testid="stExpander"]{ border:1px solid var(--border); border-radius:12px; background: var(--card); overflow:hidden; }
[data-testid="stExpander"] summary{ transition: color .15s ease; }
[data-testid="stExpander"] summary:hover{ color: var(--accent); }
[data-testid="stAlert"]{ border-radius:12px; }
[data-testid="stFileUploaderDropzone"]{ border:1px dashed var(--border); border-radius:12px; background: var(--card);
                                       transition: border-color .15s ease; }
[data-testid="stFileUploaderDropzone"]:hover{ border-color: var(--accent); }
[data-testid="stText"]{ font-family: inherit; white-space: pre-wrap; overflow-wrap: anywhere; font-size:.88rem; }
[data-testid="stHeading"] h3{ font-size:1.05rem; font-weight:600; }

/* Chat */
[data-testid="stChatMessage"]{ background: var(--card); border:1px solid var(--border); border-radius:16px;
                               padding:1rem 1.15rem; margin-bottom:.8rem; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"], [data-testid="chatAvatarIcon-user"]){
  background: rgba(91,157,255,.08); border-color: rgba(91,157,255,.35); }
[data-testid="stChatInput"]{ border-radius:14px; border:1px solid var(--border); background: var(--card); }
[data-testid="stChatInput"]:focus-within{ border-color: var(--accent); box-shadow: 0 0 0 3px rgba(91,157,255,.18); }

/* Footer */
.app-footer{ margin-top:3rem; padding-top:1rem; border-top:1px solid var(--border); text-align:center;
             color: var(--muted); font-size:.8rem; font-style: italic; }
.app-footer span{ color: var(--text); opacity:.85; font-style: normal; font-weight:500; }

@media (max-width: 768px){
  [data-testid="stMainBlockContainer"], .block-container{ padding-left:1rem; padding-right:1rem; }
  .app-title{ font-size:1.3rem; }
  .steps{ grid-template-columns:1fr; }
}
@media (prefers-reduced-motion: reduce){
  .stButton > button, [data-testid="stExpander"] summary, [data-testid="stFileUploaderDropzone"]{ transition:none; }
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


def section_label(text: str) -> None:
    st.markdown(f'<div class="side-label">{html.escape(text)}</div>', unsafe_allow_html=True)


def kv_row(label: str, value: str) -> None:
    """Label/value row. Use only for values that come from settings, never from users."""
    st.markdown(
        f'<div class="kv"><span>{html.escape(label)}</span><span>{html.escape(str(value))}</span></div>',
        unsafe_allow_html=True,
    )


def render_header(suffix: str, description: str, pills: list[tuple[str, str]]) -> None:
    """Page header. `pills` is a list of (label, tone) with tone in ok, warn, info, violet, muted."""
    pill_html = "".join(
        f'<span class="pill {html.escape(tone)}"><span class="dot"></span>{html.escape(label)}</span>'
        for label, tone in pills
    )
    st.markdown(
        '<div class="app-header"><div>'
        f'<div class="app-title" role="heading" aria-level="1">{html.escape(APP_NAME)}'
        f'<span class="app-sep">|</span>{html.escape(suffix)}</div>'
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

    return alt.Scale(domain=["standard", "agentic", "unknown"], range=[CYAN, VIOLET, MUTED])


def token_scale():
    import altair as alt

    return alt.Scale(domain=["Input", "Output"], range=[ACCENT, CYAN])
