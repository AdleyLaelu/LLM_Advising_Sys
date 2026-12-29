import os
import json
import streamlit as st
from dotenv import load_dotenv

# === Import the 3 Agents ===
from agents.user_agent import process_query
from agents.program_agent import ProgramAgent
from agents.college_agent_lora import answer_cross_program
from agents.router import route

# === Load environment variables ===
load_dotenv()

# === Streamlit Configuration ===
st.set_page_config(page_title="Curriculum Advisor (RAG + LoRA)", layout="wide")
st.title("🎓 Curriculum Advisor — Hierarchical LLM System (User + Program + College Agents)")

# ---- Sidebar: Student Profile ----
with st.sidebar:
    st.header("👩‍🎓 Student Profile")
    name = st.text_input("Your Name", value="Student A", key="name_input")
    program = st.selectbox("Program", ["BSCS", "BBA-CIS", "BSCGDD"], key="program_select")
    completed = st.text_area(
        "Completed courses (codes, comma-separated)",
        value="CSC1301, CSC1302, MATH2212",
        key="completed_input"
    )
    interests = st.text_input(
        "Interests (e.g., SWE, AI, Cybersecurity)",
        value="SWE",
        key="interests_input"
    )

    profile = {
        "name": name.strip(),
        "program": program,
        "completed": [c.strip().upper() for c in completed.split(",") if c.strip()],
        "interests": interests.strip(),
    }

    st.divider()
    st.caption(
        "💡 The system routes in-program queries to the Program Agent (RAG) "
        "and cross-program or double-count queries to the College Agent (LoRA)."
    )

# ---- Main area: User Query ----
query = st.text_area(
    "Ask about requirements, prerequisites, plans, or cross-program questions:",
    height=120,
    placeholder=(
        "Examples:\n"
        "• What BSCS core courses remain?\n"
        "• What are Area G requirements for BSCS?\n"
        "• If I switch to BBA-CIS, what can double-count?"
    ),
)

col_run, col_clear = st.columns([1, 1])

# ---- Handle query ----
if col_run.button("Run"):
    if not query.strip():
        st.warning("⚠️ Please enter a question before running.")
    else:
        # 🧠 USER AGENT: process query and build structured context
        ua_out = process_query(
            name=name,
            program=profile["program"],
            completed=completed,
            interests=profile["interests"],
            query=query
        )

        route_target = ua_out.get("route", "PROGRAM")
        st.write(f"**🧭 Routed to:** `{route_target}`")
        st.json(ua_out.get("student_profile", {}))

        # === PROGRAM AGENT ===
        if route_target == "PROGRAM":
            pa = ProgramAgent()
            result = pa.answer(query=query, program=ua_out["student_profile"]["program"])

            st.subheader("📘 Program Agent (RAG) Output")
            st.json(result)

            # ✅ Human-readable summary
            if "summary" in result and result["summary"]:
                st.markdown("---")
                st.markdown(result["summary"])

            # 🔍 Show retrieved catalog snippets
            if "retrieved_context" in result and result["retrieved_context"]:
                with st.expander("📚 View Retrieved Catalog Snippets"):
                    for i, snip in enumerate(result["retrieved_context"], 1):
                        page = snip.get("page", "?")
                        src = snip.get("source", "unknown")
                        text = snip.get("text", "")
                        st.markdown(
                            f"**Snippet {i}:** *(p.{page}) — {src}*\n\n"
                            f"> {text}"
                        )

        # === COLLEGE ADVISING AGENT (LoRA) ===
        elif route_target == "COLLEGE":
            pa = ProgramAgent()
            pa_json = pa.answer(query=query, program=ua_out["student_profile"]["program"])
            result = answer_cross_program(
                question=query,
                student_profile=ua_out["student_profile"],
                pa_json=pa_json
            )
            st.subheader("🏫 College-Advising Agent (LoRA) Output")
            st.json(result)

        # === GENERAL / PROFILE QUERY ===
        else:
            st.info("ℹ️ General question: handled locally by User Agent.")
            st.json(ua_out)

# ---- Clear button ----
if col_clear.button("Clear"):
    st.experimental_rerun()
