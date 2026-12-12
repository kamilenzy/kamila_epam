import sys
import time
from pathlib import Path

import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "src"))

from rag_pipeline import RAGPipeline
from cached_retriever import CachedRetriever


st.set_page_config(
    page_title="SDU AI Academic Advisor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)
mode = st.sidebar.radio("Retrieval mode", ["Baseline RAG", "Advanced RAG"], index=1)

# Keep each session's cache separate from other users.
if "pipelines" not in st.session_state:
    st.session_state.pipelines = {}

with st.spinner("Initializing SDU AI Academic Advisor..."):
    if mode not in st.session_state.pipelines:
        st.session_state.pipelines[mode] = (
            RAGPipeline(retriever=CachedRetriever(cache_size=128))
            if mode == "Advanced RAG" else RAGPipeline()
        )
    pipeline = st.session_state.pipelines[mode]

st.title("SDU AI Academic Advisor")

st.caption(
    "Your intelligent guide to SDU University regulations"
)

st.markdown(
    "Ask questions about academic policies, examination rules, "
    "academic integrity, credit requirements, and the use of AI."
)

st.divider()

with st.sidebar:
    st.header("About the System")
    if mode == "Advanced RAG":
        st.markdown("### Retrieval Cache")
        if st.button("Clear Retrieval Cache"):
            pipeline.retriever.clear_cache()
            st.session_state.pop("retrieval_demo", None)
        cache = pipeline.retriever.get_cache_statistics()
        st.metric("Cache Hits", cache["hits"])
        st.metric("Cache Misses", cache["misses"])
        st.metric("Hit Rate", f"{cache['hit_rate']:.1%}")
        st.caption(f"Entries: {cache['current_size']} / {cache['capacity']}")
    st.divider()
    demo_question = st.text_input("Retrieval-only test", "What is an FX grade?")
    if st.button("Run Retrieval Test"):
        if demo_question.strip():
            try:
                k = pipeline.select_top_k(demo_question)
                before = (pipeline.retriever.get_cache_statistics()["hits"]
                          if mode == "Advanced RAG" else 0)
                start = time.perf_counter_ns()
                chunks = pipeline.retriever.retrieve(demo_question, top_k=k)
                elapsed = (time.perf_counter_ns() - start) / 1_000_000
                hit = (mode == "Advanced RAG" and
                       pipeline.retriever.get_cache_statistics()["hits"] > before)
                st.session_state.retrieval_demo = {
                    "mode": mode, "ms": elapsed, "hit": hit,
                    "ids": [c["chunk_id"] for c in chunks]
                }
                st.rerun()
            except Exception as error:
                st.error(str(error))
        else:
            st.warning("Enter a question.")
    demo = st.session_state.get("retrieval_demo")
    if demo and demo["mode"] == mode:
        st.metric("Last retrieval test", f"{demo['ms']:.4f} ms")
        st.caption("Cache hit" if demo["hit"] else
                   "Cache miss" if mode == "Advanced RAG" else "Uncached retrieval")
        with st.expander("Retrieved chunk IDs"):
            st.write(demo["ids"])
    st.caption("Retrieval-only test does not call the LLM.")

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.markdown("### Knowledge Base")

    stats = pipeline.retriever.vector_store.get_statistics()

    st.metric("Indexed Documents", stats["documents"])
    st.metric("Indexed Pages", stats["pages"])
    st.metric("Indexed Chunks", stats["chunks"])

    st.divider()

    st.markdown("### System Configuration")

    st.markdown("""
    - **LLM:** Qwen2.5 7B
    - **LLM Provider:** Ollama (Local)
    - **Embeddings:** all-MiniLM-L6-v2
    - **Vector Database:** ChromaDB
    - **Retrieval:** Adaptive Top-K
    - **Citation Validation:** Enabled
    """)

    st.divider()

    st.info(
        "This assistant provides informational support. "
        "Its answers do not constitute official "
        "administrative decisions."
    )

def display_performance(result):
    with st.expander("Performance Metrics"):
        st.caption(result.get("retrieval_mode", "Baseline RAG"))
        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Retrieval Time",
            f"{result['retrieval_time'] * 1000:.4f} ms"
        )

        col2.metric(
            "Generation Time",
            f"{result['generation_time']:.2f} s"
        )

        col3.metric(
            "Total Response Time",
            f"{result['total_time']:.2f} s"
        )

        st.caption(
            "Retrieval measures document search time. "
            "Generation measures local LLM response time."
        )

def display_citation_validation(result):
    validation = result["citation_validation"]

    with st.expander("Citation Validation"):
        valid = validation["valid_citations"]
        invalid = validation["invalid_citations"]

        if invalid:
            st.warning(
                f"Invalid citation numbers: {invalid}"
            )

        elif valid:
            st.success(
                "All detected citation numbers are valid."
            )

        else:
            st.info(
                "No citations detected in the answer."
            )

        col1, col2 = st.columns(2)

        col1.metric("Valid Citations", len(valid))
        col2.metric("Invalid Citations", len(invalid))

        st.caption(
            "Citation validation checks reference numbers "
            "only. It does not guarantee factual accuracy "
            "or semantic consistency."
        )

def display_sources(result):
    sources = result["sources"]

    valid_citations = result[
        "citation_validation"
    ]["valid_citations"]

    st.markdown("#### Retrieved Sources")

    for source in sources:
        source_id = source["id"]

        if source_id in valid_citations:
            status = "Cited"
        else:
            status = "Not cited"

        title = (
            f"[{source_id}] {source['document']} "
            f"| Page {source['page']} "
            f"| {status}"
        )

        with st.expander(title):
            st.caption(
                f"Similarity: {source['similarity']:.4f}"
            )

            st.markdown("**Original document excerpt:**")

            st.text(source["text"])

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant":
            if "result" in message:
                display_sources(message["result"])
                display_citation_validation(message["result"])
                display_performance(message["result"])
if not st.session_state.messages:
    st.markdown("### Welcome to SDU AI Academic Advisor")

    st.write(
        "Get answers based on SDU University "
        "academic regulations."
    )

    st.markdown("#### Example Questions")

    col1, col2 = st.columns(2)

    with col1:
        st.info(
            "**Academic Policies**\n\n"
            "What happens if I receive an FX grade?"
        )

        st.info(
            "**Credit System**\n\n"
            "What is the difference between "
            "a Major and a Minor?"
        )

    with col2:
        st.info(
            "**Examination Rules**\n\n"
            "What happens if I am late for an exam?"
        )

        st.info(
            "**Artificial Intelligence**\n\n"
            "Can I use ChatGPT for my assignments?"
        )

    st.caption(
        "Answers are generated using indexed university "
        "regulations. Always verify important information "
        "against the original documents."
    )

question = st.chat_input(
    "Ask a question about SDU regulations..."
)

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner(
                "Searching regulations and generating answer..."
            ):
                result = pipeline.ask(question)

            result["retrieval_mode"] = mode
            st.markdown(result["answer"])
            display_sources(result)
            display_citation_validation(result)

            display_performance(result)

            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"],
                "total_time": result["total_time"],
                "result": result
            })
            st.rerun()

        except Exception as error:
            st.error(f"An error occurred: {error}")
