"""Streamlit entry point for the Multi-Agent Weather & News application."""

from uuid import uuid4

import streamlit as st

from core.memory import ConversationMemory
from ui.render import render_assistant_result
from ui.session import (
    build_refresh_query,
    initialize_session_state,
    reset_conversation,
    start_independent_session,
    submit_request,
)
from utils.cache import (
    DEFAULT_MAX_ENTRIES,
    GEOCODING_TTL_SECONDS,
    NEWS_TTL_SECONDS,
    WEATHER_TTL_SECONDS,
)

APP_TITLE = "Multi-Agent Weather & News Assistant"
EXAMPLE_PROMPTS = (
    ("Almaty weather", "What is the weather in Almaty, Kazakhstan?"),
    ("London rain", "Will it rain tomorrow in London?"),
    ("AI articles", "Show me five AI news articles."),
    ("Technology headlines", "Show me three technology headlines."),
    ("Paris + AI news", "What is the weather in Paris and what are the latest AI news articles?"),
)
CHAT_INPUT_KEY = "weather_news_chat_input"


def _capture_chat_submission() -> None:
    """Capture a chat submission before Streamlit clears its input widget."""
    query = st.session_state.get(CHAT_INPUT_KEY)
    if isinstance(query, str) and query.strip():
        st.session_state["queued_submission"] = {
            "id": uuid4().hex,
            "query": query.strip(),
        }


def _queue_submission(query: str) -> None:
    st.session_state["queued_submission"] = {
        "id": uuid4().hex,
        "query": query,
    }


def _format_ttl(seconds: int) -> str:
    if seconds >= 3600:
        return f"{seconds // 3600} hour(s)"
    if seconds >= 60:
        return f"{seconds // 60} minute(s)"
    return f"{seconds} second(s)"


def _agent_session_status(agent_name: str) -> str:
    for message in reversed(st.session_state["messages"]):
        result = message.get("result")
        if result is None:
            continue
        for agent_result in result.agent_results:
            if (
                agent_result.agent_name == agent_name
                and agent_result.execution_status == "success"
            ):
                return "Successful operation recorded this session"
    return "Not yet verified in this session"


def _render_sidebar() -> str | None:
    """Render session controls and return an optional refresh request."""
    refresh_query = None
    with st.sidebar:
        st.subheader("Controls")
        st.session_state["execution_strategy"] = st.radio(
            "Combined-request strategy",
            ("parallel", "sequential"),
            index=(
                0
                if st.session_state["execution_strategy"] == "parallel"
                else 1
            ),
            help="Parallel runs independent agents together; sequential runs them one after the other.",
            horizontal=True,
        )
        st.caption("Parallel runs agents together; sequential runs them in order.")
        st.session_state["show_technical_details"] = st.toggle(
            "Show technical execution details",
            value=st.session_state["show_technical_details"],
        )
        if st.button("Reset conversation", width="stretch"):
            reset_conversation(st.session_state)
            st.toast("Conversation, memory, and conversation statistics reset.")

        supervisor = st.session_state["supervisor"]
        cache = supervisor.tool_cache
        stats = st.session_state["session_stats"]
        with st.expander("System and agents"):
            st.caption("Deterministic agents · MCP integration · no API keys")
            st.write(f"Weather: {_agent_session_status('Weather Agent')}")
            st.write(f"News: {_agent_session_status('News Agent')}")
        with st.expander("Cache and refresh"):
            st.caption(f"Entries: {cache.size} / {DEFAULT_MAX_ENTRIES}")
            st.caption(
                f"TTL — geocoding: {_format_ttl(GEOCODING_TTL_SECONDS)}; "
                f"weather: {_format_ttl(WEATHER_TTL_SECONDS)}; "
                f"news: {_format_ttl(NEWS_TTL_SECONDS)}"
            )
            st.caption(f"Observed hits: {stats['cache_hits']} · misses: {stats['cache_misses']}")
            if supervisor.memory.state.news_context is not None:
                if st.button("Refresh current news", width="stretch"):
                    refresh_query = build_refresh_query(supervisor.memory.state.news_context)
            if st.button("Clear data cache", width="stretch"):
                cache.clear()
                st.toast("Provider-result cache cleared for this session.")
            st.caption("Conversation reset keeps the data cache.")
        with st.expander("More conversation controls"):
            if (
                supervisor.memory.state.pending_location_clarification is not None
                and st.button("Clear pending clarification", width="stretch")
            ):
                supervisor.memory.clear_pending_clarification()
                st.toast("Pending location clarification cleared.")
            if supervisor.memory.state.displayed_news_articles and st.button(
                "Reset news deduplication history", width="stretch"
            ):
                supervisor.memory.clear_displayed_article_history()
                st.toast("Conversation-specific article history cleared.")
            if st.button("Start new independent session", width="stretch"):
                start_independent_session(st.session_state)
                st.toast("Started a new isolated conversation and cache.")

        stats = st.session_state["session_stats"]
        durations = stats["request_durations_seconds"]
        average = sum(durations) / len(durations) if durations else None
        with st.expander("Session statistics"):
            rows = (
                ("Submitted requests", stats["submitted_requests"]),
                ("Successful", stats["successful_requests"]),
                ("Partial successes", stats["partial_successes"]),
                ("Clarifications", stats["clarification_requests"]),
                ("No results", stats["no_result_requests"]),
                ("Failures", stats["failed_requests"]),
                ("Actual MCP tool calls", stats["mcp_tool_invocations"]),
                ("Cache hits / misses", f"{stats['cache_hits']} / {stats['cache_misses']}"),
                ("Retry attempts", stats["retry_attempts"]),
                ("Average wall time", f"{average:.2f}s" if average is not None else "Unavailable"),
            )
            for index in range(0, len(rows), 2):
                columns = st.columns(2)
                for column, (label, value) in zip(columns, rows[index:index + 2]):
                    column.metric(label, value)
    return refresh_query


def _render_prompt_buttons() -> str | None:
    if st.session_state["messages"]:
        return None
    st.markdown("**Try an example**")
    selected = None
    columns = st.columns(3)
    for column, (category, indexes) in zip(
        columns, (("🌤 Weather", (0, 1)), ("📰 News", (2, 3)), ("🔀 Combined request", (4,)))
    ):
        column.markdown(f"**{category}**")
        for index in indexes:
            label, prompt = EXAMPLE_PROMPTS[index]
            if column.button(label, key=f"example_prompt_{index}", width="stretch", help=prompt):
                selected = prompt
    return selected


def _render_messages() -> str | None:
    messages = st.session_state["messages"]
    latest_news_submission = None
    for message in reversed(messages):
        result = message.get("result")
        if result and any(
            item.agent_name == "News Agent"
            and item.execution_status in {"success", "partial_success"}
            for item in result.agent_results
        ):
            latest_news_submission = message.get("submission_id")
            break

    show_more = None
    for message in messages:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.text(message["content"])
                continue
            if message.get("error"):
                st.error(message["content"])
                continue
            result = message.get("result")
            if result is not None:
                render_assistant_result(
                    result,
                    wall_time_seconds=message["wall_time_seconds"],
                    show_technical_details=st.session_state[
                        "show_technical_details"
                    ],
                )
                if message.get("submission_id") == latest_news_submission:
                    if st.button(
                        "Show five more",
                        key=f"show_more_{latest_news_submission}",
                    ):
                        show_more = "five more"
            else:
                st.text(message["content"])
    return show_more


def _render_location_clarification() -> str | None:
    """Offer explicit numbered selection controls for real pending candidates."""
    pending = st.session_state["supervisor"].memory.state.pending_location_clarification
    if pending is None:
        return None
    st.markdown("#### Choose a confirmed weather location")
    for index, candidate in enumerate(pending.candidates, start=1):
        parts = [
            candidate.name,
            candidate.admin1,
            candidate.country,
            candidate.country_code,
        ]
        st.text(f"{index}. " + ", ".join(part for part in parts if part))
    if not pending.candidates:
        st.warning("No valid location candidates are available. Type a clarification.")
        return None
    option = st.radio(
        "Select a candidate number",
        options=[str(index) for index in range(1, len(pending.candidates) + 1)],
        key="location_candidate_number",
        horizontal=True,
    )
    if st.button("Use selected location", key="confirm_location_selection"):
        return option
    st.caption("You can also type a unique city, region, or country in the chat.")
    return None


def main() -> None:
    """Render the chat UI and delegate every request to the session Supervisor."""
    st.set_page_config(page_title=APP_TITLE, page_icon="🌦️", layout="wide")
    initialize_session_state(st.session_state)

    refresh_query = _render_sidebar()
    st.header(APP_TITLE, divider="blue")
    st.caption(
        "MCP-powered assistant with PPALE lifecycle and context-aware orchestration."
    )

    example_query = _render_prompt_buttons()
    show_more_query = _render_messages()
    candidate_query = _render_location_clarification()

    chat_value = st.chat_input(
        "Ask about weather, forecasts, or recent news...",
        key=CHAT_INPUT_KEY,
        on_submit=_capture_chat_submission,
    )
    if chat_value and "queued_submission" not in st.session_state:
        _queue_submission(chat_value)
    if example_query:
        _queue_submission(example_query)
    elif show_more_query:
        _queue_submission(show_more_query)
    elif candidate_query:
        _queue_submission(candidate_query)
    elif refresh_query:
        _queue_submission(refresh_query)

    queued = st.session_state.pop("queued_submission", None)
    if isinstance(queued, dict):
        query = queued.get("query")
        identifier = queued.get("id")
        if isinstance(query, str) and isinstance(identifier, str):
            submit_request(
                st.session_state,
                query,
                submission_id=identifier,
                strategy=st.session_state["execution_strategy"],
            )
            st.rerun()


if __name__ == "__main__":
    main()
