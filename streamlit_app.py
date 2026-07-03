#!/usr/bin/env python3
"""
Streamlit UI for the AI Order Entry Agent.

Run with:
    streamlit run streamlit_app.py

Requires this file to sit alongside app.py (the LangGraph agent module) in
the same directory, and OPENAI_API_KEY to be set in your environment.
"""

import tempfile
import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.types import Command

from app import build_graph, parse_email_and_pdf, REQUIRED_FIELDS

st.set_page_config(page_title="AI Order Entry Agent", page_icon="📦", layout="wide")


@st.cache_resource
def get_graph():
    """Compile the LangGraph graph once per server process."""
    return build_graph()


def init_session():
    defaults = {
        "thread_id": str(uuid.uuid4()),
        "stage": "input",          # input -> waiting -> done
        "chat_log": [],            # list of (role, text) tuples
        "extracted_fields": {},
        "tracking_id_msg": None,
    }
    for key, val in defaults.items():
        st.session_state.setdefault(key, val)


def reset_session():
    for key in ["thread_id", "stage", "chat_log", "extracted_fields", "tracking_id_msg"]:
        st.session_state.pop(key, None)


def advance_graph(result: dict):
    """Update session state after any graph.invoke() call - handles both
    the 'paused on a follow-up question' and 'finished' cases."""
    if "__interrupt__" in result:
        question = result["__interrupt__"][0].value
        st.session_state.chat_log.append(("assistant", question))
        st.session_state.stage = "waiting"
        st.session_state.extracted_fields = result.get(
            "extracted_fields", st.session_state.extracted_fields
        )
    else:
        st.session_state.stage = "done"
        st.session_state.extracted_fields = result.get("extracted_fields", {})
        tracking_msgs = [
            m.content
            for m in result["messages"]
            if isinstance(m, AIMessage) and "Tracking ID" in m.content
        ]
        st.session_state.tracking_id_msg = tracking_msgs[-1] if tracking_msgs else None


init_session()
graph = get_graph()
config = {"configurable": {"thread_id": st.session_state.thread_id}}

st.title("📦 AI Order Entry Agent")
st.caption(
    "Upload a customer email (.eml) or paste the content manually. "
    "The agent extracts shipment details, asks for anything missing, "
    "and creates the shipment via the mocked API."
)

# ---------------------------------------------------------------------------
# Sidebar - live progress, always visible
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("📋 Extracted Fields")
    fields = st.session_state.extracted_fields
    if fields:
        for f in REQUIRED_FIELDS:
            val = fields.get(f)
            filled = val not in (None, "")
            st.write(f"{'✅' if filled else '❌'} **{f}**: {val if filled else '—'}")
    else:
        st.caption("No fields extracted yet.")

    st.divider()
    if st.session_state.stage != "input" and st.button("🔄 Start a new order"):
        reset_session()
        st.rerun()

# ---------------------------------------------------------------------------
# Stage: collect input
# ---------------------------------------------------------------------------
if st.session_state.stage == "input":
    tab_upload, tab_manual = st.tabs(["📎 Upload .eml", "✍️ Paste manually"])

    email_body, pdf_text = "", ""

    with tab_upload:
        uploaded = st.file_uploader("Customer email (.eml)", type=["eml"])
        if uploaded is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".eml") as tmp:
                tmp.write(uploaded.getvalue())
                tmp_path = tmp.name
            email_body, pdf_text = parse_email_and_pdf(tmp_path)
            st.text_area("Parsed email body", email_body, height=120, disabled=True)
            st.text_area("Parsed PDF content", pdf_text, height=180, disabled=True)

    with tab_manual:
        manual_email = st.text_area("Email body", height=120, key="manual_email")
        manual_pdf = st.text_area("PDF / attachment content", height=180, key="manual_pdf")
        if manual_email or manual_pdf:
            email_body, pdf_text = manual_email, manual_pdf

    if st.button("🚀 Process Order", type="primary", disabled=not (email_body or pdf_text)):
        st.session_state.chat_log = [("user", f"Email:\n{email_body}\n\nPDF:\n{pdf_text}")]
        initial_state = {
            "messages": [
                SystemMessage(
                    content="You are an order entry assistant. Extract shipment details from the user's input."
                ),
                HumanMessage(content=f"Email body:\n{email_body}\n\nPDF content:\n{pdf_text}"),
            ],
            "extracted_fields": {},
            "missing_fields": [],
            "followup_rounds": 0,
            "final_response": "",
        }
        with st.spinner("Extracting shipment details..."):
            result = graph.invoke(initial_state, config)
        advance_graph(result)
        st.rerun()

# ---------------------------------------------------------------------------
# Stage: waiting on a follow-up answer (interrupt)
# ---------------------------------------------------------------------------
elif st.session_state.stage == "waiting":
    st.info("The agent needs more information to complete this shipment.")

    for role, text in st.session_state.chat_log:
        with st.chat_message("user" if role == "user" else "assistant"):
            st.write(text)

    answer = st.chat_input("Type your answer...")
    if answer:
        st.session_state.chat_log.append(("user", answer))
        with st.spinner("Updating shipment details..."):
            result = graph.invoke(Command(resume=answer), config)
        advance_graph(result)
        st.rerun()

# ---------------------------------------------------------------------------
# Stage: done
# ---------------------------------------------------------------------------
elif st.session_state.stage == "done":
    for role, text in st.session_state.chat_log:
        with st.chat_message("user" if role == "user" else "assistant"):
            st.write(text)

    if st.session_state.tracking_id_msg:
        st.success(st.session_state.tracking_id_msg)
    else:
        st.warning(
            "The agent finished without creating a shipment. "
            "Check the extracted fields in the sidebar - something may "
            "still be missing or invalid after the maximum follow-up rounds."
        )
        st.json(st.session_state.extracted_fields)
