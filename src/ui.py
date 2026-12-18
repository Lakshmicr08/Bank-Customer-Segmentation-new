"""Styling helpers: navy / white banking theme."""
import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', sans-serif; }
.stApp { background: #F5F8FC; }
.block-container { padding-top: 1.4rem; max-width: 1300px; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0B1F3A 0%, #12305A 100%); }
[data-testid="stSidebar"] * { color: #FFFFFF !important; }
.brand { font-size: 1.25rem; font-weight: 700; letter-spacing: .3px; margin-bottom: .2rem; }
.brand-sub { font-size: .8rem; opacity: .75; margin-bottom: 1rem; }
.hero { background: linear-gradient(120deg, #0B1F3A 0%, #1F4E8C 100%); border-radius: 16px;
        padding: 28px 34px; margin-bottom: 20px; box-shadow: 0 6px 20px rgba(11,31,58,.18); }
.hero .t { color: #FFFFFF !important; font-size: 1.9rem; font-weight: 700; margin: 0; }
.hero .s { color: #C9D8EE !important; font-size: 1rem; margin-top: 6px; }
.metric-card { background: #FFFFFF; border-radius: 14px; padding: 16px 18px; min-height: 108px;
        box-shadow: 0 2px 10px rgba(11,31,58,.08); transition: transform .2s ease, box-shadow .2s ease; }
.metric-card:hover { transform: translateY(-3px); box-shadow: 0 8px 20px rgba(11,31,58,.14); }
.mc-label { font-size: .78rem; text-transform: uppercase; letter-spacing: .6px; color: #5B6B84; font-weight: 600; }
.mc-value { font-size: 1.75rem; font-weight: 700; color: #0B1F3A; margin-top: 4px; }
.mc-sub { font-size: .8rem; color: #7A889E; margin-top: 2px; }
.flow { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin: 8px 0 16px 0; }
.flow .node { background: #0B1F3A; color: #FFFFFF; padding: 9px 14px; border-radius: 10px;
        font-size: .85rem; font-weight: 600; }
.flow .node.hl { background: #F5A623; color: #0B1F3A; }
.flow .node.ml { background: #7C5CFF; }
.flow .arrow { color: #1F6FEB; font-size: 1.2rem; font-weight: 700; }
.seg-card { background: #FFFFFF; border-left: 6px solid #1F6FEB; border-radius: 10px;
        padding: 14px 18px; margin-bottom: 12px; box-shadow: 0 2px 8px rgba(11,31,58,.07); }
.seg-card h4 { margin: 0 0 6px 0; color: #0B1F3A; }
.seg-card p { margin: 0; color: #334155; font-size: .92rem; line-height: 1.5; }
.explain { background: #E8F1FE; border-radius: 10px; padding: 12px 16px; color: #0B1F3A; font-size: .92rem; }
</style>
"""

SEG_BORDERS = ["#1F6FEB", "#14B8A6", "#F5A623", "#7C5CFF", "#EF4444", "#64748B"]


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title, subtitle):
    st.markdown(f'<div class="hero"><div class="t">{title}</div><div class="s">{subtitle}</div></div>',
                unsafe_allow_html=True)


def card_html(label, value, sub="", accent="#1F6FEB"):
    return (f'<div class="metric-card" style="border-top:4px solid {accent}">'
            f'<div class="mc-label">{label}</div><div class="mc-value">{value}</div>'
            f'<div class="mc-sub">{sub}</div></div>')


def cards(items):
    """items: list of (label, value, sub[, accent])."""
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        col.markdown(card_html(*item), unsafe_allow_html=True)


def flow(steps):
    """steps: list of (text, kind) where kind in '', 'hl', 'ml'."""
    parts = []
    for i, (text, kind) in enumerate(steps):
        parts.append(f'<div class="node {kind}">{text}</div>')
        if i < len(steps) - 1:
            parts.append('<div class="arrow">➜</div>')
    st.markdown('<div class="flow">' + "".join(parts) + "</div>", unsafe_allow_html=True)


def explain(text):
    st.markdown(f'<div class="explain">{text}</div>', unsafe_allow_html=True)


def seg_card(name, text, idx):
    color = SEG_BORDERS[idx % len(SEG_BORDERS)]
    st.markdown(f'<div class="seg-card" style="border-left-color:{color}"><h4>{name}</h4><p>{text}</p></div>',
                unsafe_allow_html=True)
