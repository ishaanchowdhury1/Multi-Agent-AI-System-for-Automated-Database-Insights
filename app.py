    """)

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

with col2:
    st.write("")
    st.write("")
    run_btn = st.button("🚀 Run Pipeline", use_container_width=True, type="primary")
    clear_btn = st.button("🗑️ Clear Output", use_container_width=True)

if clear_btn:
    st.session_state.pop("results", None)
    st.rerun()

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
BADGE = {
    "supervisor": ("badge-supervisor", "🧭 SUPERVISOR"),
    "analyst":    ("badge-analyst",    "📊 ANALYST"),
    "expert":     ("badge-expert",     "🔬 EXPERT"),
    "reviewer":   ("badge-reviewer",   "📝 REVIEWER"),
}

if run_btn:
    if not api_key:
        st.error("⚠️ Please enter your OpenAI API key in the sidebar.")
        st.stop()
    if not prompt.strip():
        st.error("⚠️ Please enter a prompt.")
        st.stop()

    try:
        # Init DB
        conn = init_db()
        set_connection(conn)

        pipeline = build_pipeline(api_key)

        st.divider()
        st.subheader("📡 Live Agent Output")

        results = []
        pdf_path = None
        output_container = st.container()

        with output_container:
            with st.spinner("Agents are working..."):
                for node, messages in run_pipeline(pipeline, prompt):
                    cls, label = BADGE.get(node, ("badge-supervisor", node.upper()))
                    st.markdown(f'<span class="node-badge {cls}">{label}</span>', unsafe_allow_html=True)

                    for msg in messages:
                        content = msg.content if hasattr(msg, "content") else str(msg)
                        if not content:
                            continue

                        msg_type = getattr(msg, "type", "ai")

                        if msg_type == "human":
                            with st.chat_message("user"):
                                st.write(content)
                        else:
                            with st.chat_message("assistant"):
                                st.write(content)

                        results.append((node, msg_type, content))

                        # Check if a PDF was generated
                        if "/tmp/" in content and content.endswith(".pdf"):
                            pdf_path = content.strip()

                    st.divider()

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

elif "results" in st.session_state:
    st.divider()
    st.subheader("📡 Previous Output")
    for node, msg_type, content in st.session_state["results"]:
        cls, label = BADGE.get(node, ("badge-supervisor", node.upper()))
        st.markdown(f'<span class="node-badge {cls}">{label}</span>', unsafe_allow_html=True)
        role = "user" if msg_type == "human" else "assistant"
        with st.chat_message(role):
            st.write(content)
