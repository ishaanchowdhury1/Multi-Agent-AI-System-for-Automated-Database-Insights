"""
Streamlit UI for Multi-Agent AI System for Automated Database Insights
"""

import os
import streamlit as st
from agents import build_pipeline, init_db, run_pipeline
from db import DEFAULT_DB_PATH, TABLE_DESCRIPTIONS, ReadOnlyDB, ensure_demo_db
from demo_mode import DemoLLM

DEMO = "Offline demo (scripted, no key needed)"
LIVE = "Live (your OpenAI key, GPT-4o-mini)"


@st.cache_resource
def schema_text() -> str:
    handle = ReadOnlyDB(ensure_demo_db(DEFAULT_DB_PATH))
    text = handle.schema_text()
    handle.close()
    return text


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
    .badge-controller { background: #1A237E; color: #82B1FF; }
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
# Sidebar: mode, API key, database info
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Configuration")
    mode = st.radio("Mode", [DEMO, LIVE], key="mode")
    api_key = ""
    if mode == LIVE:
        api_key = st.text_input(
            "OpenAI API Key",
            type="password",
            placeholder="sk-...",
            help="Your key is never stored. It's used only for this session.",
        )
        st.caption("🔒 Key is only held in memory for this session.")
    else:
        st.caption(
            "No AI model is used in this mode. The questions and SQL are written by hand. "
            "The numbers are computed live from the database through the same read-only "
            "layer and checked pipeline as the live mode."
        )

    st.divider()
    st.header("🗄️ Database")
    st.markdown("**Tables:**\n" + "\n".join(f"- `{name}`: {text}" for name, text in TABLE_DESCRIPTIONS))
    with st.expander("Full schema"):
        st.code(schema_text(), language=None)
    st.caption("Made-up data. The agents can only read it, never change it.")

    st.divider()
    st.header("🧠 Agent Pipeline")
    st.code(
        "Controller (fixed order, checks + retries)\n"
        "  ├─ Analyst    (asks questions)\n"
        "  ├─ Expert     (queries DB)\n"
        "  └─ Reviewer   (writes report + PDF)",
        language=None,
    )

# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------
col1, col2 = st.columns([2, 1])

with col1:
    prompt = st.text_area(
        "What would you like to know?",
        value="Generate a summary report based on the tables in my database.",
        height=100,
    )
    if mode == DEMO:
        st.caption("In demo mode the request text is not used: the script always runs the same 10 questions.")

with col2:
    st.write("")
    st.write("")
    run_btn = st.button("🚀 Run Pipeline", use_container_width=True, type="primary")
    clear_btn = st.button("🗑️ Clear Output", use_container_width=True)

if clear_btn:
    st.session_state.pop("results", None)
    st.session_state.pop("audit", None)
    st.rerun()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
BADGE = {
    "analyst":  ("badge-analyst",  "📊 ANALYST"),
    "expert":   ("badge-expert",   "🔬 EXPERT"),
    "reviewer": ("badge-reviewer", "📝 REVIEWER"),
}


def show_message(role, content):
    """Draw one agent message. Notes from the controller ('Check: ...') stand out."""
    if content.startswith("Check:"):
        st.warning(content)
        return
    with st.chat_message(role):
        st.write(content)


def show_audit(queries):
    """List every SQL query that was run, with its result or its error."""
    good = sum(1 for q in queries if q["ok"])
    with st.expander(f"🔎 SQL audit trail: {len(queries)} queries run, {good} worked", expanded=False):
        for number, q in enumerate(queries, 1):
            st.markdown(f"**Query {number}** {'✅' if q['ok'] else '❌ refused or failed'}")
            st.code(q["sql"], language="sql")
            st.code(q["text"], language=None)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if run_btn:
    if mode == LIVE and not api_key:
        st.error("⚠️ Please enter your OpenAI API key in the sidebar.")
        st.stop()
    if not prompt.strip():
        st.error("⚠️ Please enter a prompt.")
        st.stop()

    handle = None
    try:
        handle = init_db()
        if mode == DEMO:
            pipeline = build_pipeline(llm=DemoLLM(handle), db=handle)
        else:
            pipeline = build_pipeline(api_key, db=handle)

        st.divider()
        st.subheader("📡 Live Agent Output")
        if mode == DEMO:
            st.info("Scripted demo: no AI model is used. Switch to Live mode to run GPT-4o-mini.")

        results = []
        pdf_path = None
        output_container = st.container()

        with output_container:
            with st.spinner("Agents are working..."):
                for node, messages in run_pipeline(pipeline, prompt):
                    cls, label = BADGE.get(node, ("badge-controller", node.upper()))
                    st.markdown(f'<span class="node-badge {cls}">{label}</span>', unsafe_allow_html=True)

                    for msg in messages:
                        content = msg.content if hasattr(msg, "content") else str(msg)
                        if not content:
                            continue

                        msg_type = getattr(msg, "type", "ai")
                        show_message("user" if msg_type == "human" else "assistant", content)
                        results.append((node, msg_type, content))

                        # Check if a PDF was generated
                        if "/tmp/" in content and content.endswith(".pdf"):
                            pdf_path = content.strip()

                    st.divider()

        audit = list(pipeline.log.queries)

    except Exception as e:
        # LangChain may wrap OpenAI errors in subclasses, so check the whole class family
        error_names = [c.__name__ for c in type(e).__mro__]
        if "AuthenticationError" in error_names:
            st.error("Your OpenAI API key was not accepted. Please check it and try again.")
        elif "RateLimitError" in error_names:
            st.error("OpenAI says this key is out of credit or sending too many requests. Please check your OpenAI account.")
        elif "GraphRecursionError" in error_names:
            st.error("The agents took too many steps and were stopped. Please try again.")
        elif "APIConnectionError" in error_names or "APITimeoutError" in error_names:
            st.error("Could not reach OpenAI. Please check your internet connection and try again.")
        else:
            st.error(f"Something went wrong: {e}")
        st.stop()
    finally:
        if handle is not None:
            handle.close()

    show_audit(audit)

    # PDF download
    if pdf_path and os.path.exists(pdf_path):
        st.success("✅ PDF report generated!")
        with open(pdf_path, "rb") as f:
            st.download_button(
                label="📥 Download PDF Report",
                data=f,
                file_name=os.path.basename(pdf_path),
                mime="application/pdf",
                use_container_width=True,
            )
    else:
        st.warning("The agents finished, but no PDF report was created. Please run the pipeline again.")

    st.session_state["results"] = results
    st.session_state["audit"] = audit

elif "results" in st.session_state:
    st.divider()
    st.subheader("📡 Previous Output")
    for node, msg_type, content in st.session_state["results"]:
        cls, label = BADGE.get(node, ("badge-controller", node.upper()))
        st.markdown(f'<span class="node-badge {cls}">{label}</span>', unsafe_allow_html=True)
        show_message("user" if msg_type == "human" else "assistant", content)
    if st.session_state.get("audit"):
        show_audit(st.session_state["audit"])
