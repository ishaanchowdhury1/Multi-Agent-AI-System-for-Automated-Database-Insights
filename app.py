"""
Streamlit UI for Multi-Agent AI System for Automated Database Insights
"""

import os
import streamlit as st
from agents import init_db, set_connection, build_pipeline, run_pipeline

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Multi-Agent DB Insights",
    page_icon="🤖",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Inter:wght@300;400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .main-title {
        font-family: 'Space Mono', monospace;
        font-size: 2.2rem;
        font-weight: 700;
        color: #00E5FF;
        letter-spacing: -1px;
    }
    .subtitle {
        color: #90A4AE;
        font-size: 0.95rem;
        margin-top: -10px;
        margin-bottom: 24px;
    }
    .node-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
        font-family: 'Space Mono', monospace;
        margin-bottom: 6px;
    }
    .badge-supervisor { background: #1A237E; color: #82B1FF; }
    .badge-analyst    { background: #1B5E20; color: #69F0AE; }
    .badge-expert     { background: #4A148C; color: #EA80FC; }
    .badge-reviewer   { background: #BF360C; color: #FFAB40; }
    .stTextArea textarea {
        font-family: 'Inter', sans-serif;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown('<div class="main-title">🤖 Multi-Agent DB Insights</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Powered by LangGraph · GPT-4o-mini · SQLite</div>', unsafe_allow_html=True)
st.divider()

# ---------------------------------------------------------------------------
# Sidebar — API key + DB info
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input(
        "OpenAI API Key",
        type="password",
        placeholder="sk-...",
        help="Your key is never stored. It's used only for this session.",
    )
    st.caption("🔒 Key is only held in memory for this session.")

    st.divider()
    st.header("🗄️ Database")
    st.markdown("""
**Tables:**
- `users` — 15 sample users
- `orders` — 15 sample orders

**Schema:**
