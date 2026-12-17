"""Chat interface for the airport investment screening agent."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from airport_agent.agent import answer_question
from airport_agent.config import load_settings
from airport_agent.render import Answer
from airport_agent.session import SessionMemory
from airport_agent.snapshot import load_store

EXAMPLES = (
    "Which airports in New England are strong candidates for terminal expansion?",
    "Compare LA and Santa Ana airport congestion levels.",
    "What is the percentage of long haul flights out of Anchorage airport?",
    "What is the unmet flight demand in SFO airport and why?",
)


def main() -> None:
    st.set_page_config(page_title="Airport investment intelligence", layout="centered")
    settings = load_settings()
    try:
        store = load_store(settings.snapshot_dir)
    except FileNotFoundError as exc:
        st.title("Airport investment intelligence")
        st.error(str(exc))
        st.stop()

    if "memory" not in st.session_state:
        st.session_state.memory = SessionMemory()
        st.session_state.messages = []
        st.session_state.model_status = _model_status(settings, None)

    st.title("Airport investment intelligence")
    st.caption(
        "Screens US airports for a modernization feasibility study. "
        "Every figure is computed from the snapshot. The model only chooses a tool."
    )
    data_column, model_column = st.columns(2)
    data_column.caption("Data: " + _data_caption(store))
    model_column.caption("Model: " + st.session_state.model_status)

    left, right = st.columns(2)
    pending = None
    for index, question in enumerate(EXAMPLES):
        column = left if index % 2 == 0 else right
        if column.button(question, key=f"example_{index}", width="stretch"):
            pending = question
    if st.button("Reset conversation", key="reset"):
        st.session_state.memory = SessionMemory()
        st.session_state.messages = []
        st.session_state.model_status = _model_status(settings, None)
        st.rerun()
    typed = st.chat_input("Ask about capacity, congestion, long-haul share, or demand")
    if typed:
        pending = typed
    if pending:
        _consume(pending, store, settings)
        st.rerun()

    for index, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown(message["text"])
                continue
            _show(message["answer"])
            follow = message["answer"].follow_up
            if follow and index == len(st.session_state.messages) - 1:
                if st.button(follow, key="follow_up"):
                    _consume(follow, store, settings)
                    st.rerun()
    # Keep the last follow-up above the pinned chat box.
    st.markdown("<div style='height: 5rem'></div>", unsafe_allow_html=True)


def _consume(question: str, store, settings) -> None:
    st.session_state.messages.append({"role": "user", "text": question})
    answer = answer_question(question, st.session_state.memory, store, settings)
    st.session_state.messages.append({"role": "assistant", "answer": answer})
    st.session_state.model_status = _model_status(settings, answer)


def _show(answer: Answer) -> None:
    if answer.model_note:
        st.info(answer.model_note)
    if answer.planner_source == "llm":
        elapsed = ""
        if answer.elapsed_seconds is not None:
            elapsed = f" in {answer.elapsed_seconds:.1f}s"
        st.markdown(
            f"Planner: {answer.provider} model {answer.model_id} selected "
            f"{answer.validated_intent}{elapsed}. No fallback."
        )
    st.markdown(answer.lead)
    st.markdown("> " + answer.caveat)
    if answer.assumptions:
        st.caption(" ".join(answer.assumptions))
    if answer.body:
        st.markdown(answer.body)
    if answer.table_rows:
        st.dataframe(pd.DataFrame(answer.table_rows), hide_index=True, width="stretch")
    if answer.chart_rows:
        frame = pd.DataFrame(answer.chart_rows)
        x_column = frame.columns[0]
        y_column = frame.columns[1]
        if answer.chart_title:
            st.caption(answer.chart_title)
        # Keep the row order. st.bar_chart sorts categories alphabetically.
        chart = (
            alt.Chart(frame)
            .mark_bar()
            .encode(
                x=alt.X(x_column, sort=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y(y_column),
            )
        )
        st.altair_chart(chart, width="stretch")
    with st.expander("Calculations, coverage, and sources"):
        if answer.calculation:
            st.markdown(answer.calculation)
        if answer.coverage:
            st.markdown(answer.coverage)
        for label, url in answer.sources:
            st.markdown(f"- [{label}]({url})")


def _data_caption(store) -> str:
    manifest = store.manifest
    traffic = manifest.get("traffic_period", "traffic period unavailable")
    flights = manifest.get("flight_period", "flight period unavailable")
    return f"{traffic}. Flights: {flights}."


def _model_status(settings, answer: Answer | None) -> str:
    if settings.provider == "cursor":
        model_name = (answer.model_id if answer and answer.model_id else settings.cursor_model) or "Grok"
        if not settings.cursor_api_key:
            return "Deterministic demo (Cursor mode has no API key)"
        if answer and answer.used_fallback:
            return f"Cursor planner failed; deterministic demo used ({model_name})"
        if answer and answer.planner_source == "llm":
            return f"Live Cursor planner: {model_name}"
        return f"Cursor planner configured: {model_name}"
    if not settings.live_model:
        return "Deterministic demo (no API key)"
    if answer and answer.used_fallback:
        return f"Live model failed; deterministic demo used ({settings.model})"
    if answer and answer.planner_source == "llm":
        return f"Live model: {answer.model_id or settings.model}"
    return f"Live model configured: {settings.model}"


main()
