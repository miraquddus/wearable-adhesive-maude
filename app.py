"""Streamlit chat for the study. Run with: streamlit run app.py"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from wearables.chatbot.agent import EvidenceAssistant, history, make_client
from wearables.chatbot.db import load

EXAMPLES = [
    "Which device group has the highest share of reports coded as detachment?",
    "Show me examples of reports where a sensor came off during exercise or sweating.",
    "How many reports describe blisters or wounds, by device group?",
    "What skin-related patient problems are most common for ECG patches?",
    "Has the number of adhesion-coded reports for over-the-counter CGMs changed since 2024?",
]

st.set_page_config(page_title="Wearable Device Adhesion Reports", page_icon="🩹")
st.title("When wearables don't stick")
st.caption(
    "Ask about FDA adverse-event reports for skin-worn devices (CGMs, insulin pumps, ECG patches), "
    "2019 to Nov 2026. Answers come from the study tables and quote real report excerpts. "
    "Not medical advice; MAUDE data cannot compare how often problems occur."
)


@st.cache_resource
def get_bot() -> EvidenceAssistant:
    return EvidenceAssistant(make_client(), load())


try:
    bot = get_bot()
except Exception as err:
    st.error(f"Setup needed: {err}")
    st.stop()

st.session_state.setdefault("turns", [])
with st.sidebar:
    st.subheader("Try asking")
    for ex in EXAMPLES:
        if st.button(ex, use_container_width=True):
            st.session_state.pending = ex
    if st.button("Clear chat"):
        st.session_state.turns = []


def show(result) -> None:
    st.markdown(result.answer)
    if result.calls:
        with st.expander(f"Evidence ({len(result.calls)} tool calls)"):
            for c in result.calls:
                out = c["output"]
                if c["tool"] == "run_sql":
                    st.code(out.get("sql", c["input"].get("sql", "")), language="sql")
                    if "error" in out:
                        st.warning(out["error"])
                    else:
                        st.dataframe(pd.DataFrame(out["rows"], columns=out["columns"]), hide_index=True)
                else:
                    st.caption(f"search_reports: {c['input']}")
                    for r in out.get("results", []):
                        st.markdown(f"> {r['excerpt']}  \n[{r['report_key']}]({r['fda_link']}) · {r['group']} · {r['label']}")
    st.caption(f"{result.steps} model calls · {result.tokens:,} tokens")


for q, r in st.session_state.turns:
    st.chat_message("user").markdown(q)
    with st.chat_message("assistant"):
        show(r)

question = st.chat_input("Ask about the reports") or st.session_state.pop("pending", None)
if question:
    st.chat_message("user").markdown(question)
    with st.chat_message("assistant"), st.spinner("Checking the data..."):
        result = bot.ask(question, history([(q, r.answer) for q, r in st.session_state.turns[-4:]]))
        show(result)
    st.session_state.turns.append((question, result))
