"""VeriRAG — Streamlit frontend.

Talks to the FastAPI backend over HTTP; consumes the SSE streaming endpoint
so answers render token-by-token, then shows citations, verification scores,
and a live observability dashboard.
"""
import json
import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("VERIRAG_API_URL", "http://localhost:8000")

st.set_page_config(page_title="VeriRAG", page_icon="🛡️", layout="wide")


# ------------------------------------------------------------------ helpers
def api_get(path: str):
    resp = requests.get(f"{API_URL}{path}", timeout=30)
    resp.raise_for_status()
    return resp.json()


def api_post(path: str, **kwargs):
    resp = requests.post(f"{API_URL}{path}", timeout=120, **kwargs)
    resp.raise_for_status()
    return resp.json()


def sse_events(question: str, top_k: int):
    """Yield (event, data) tuples from the backend's SSE stream."""
    with requests.post(
        f"{API_URL}/query/stream",
        json={"question": question, "top_k": top_k},
        stream=True,
        timeout=300,
    ) as resp:
        resp.raise_for_status()
        event = None
        for raw_line in resp.iter_lines(decode_unicode=True):
            if raw_line is None:
                continue
            line = raw_line.strip()
            if line.startswith("event:"):
                event = line[len("event:"):].strip()
            elif line.startswith("data:") and event:
                yield event, json.loads(line[len("data:"):].strip())
                if event == "done":
                    return


def verdict_badge(verdict: str) -> str:
    return {
        "grounded": "🟢 Grounded",
        "partially_grounded": "🟡 Partially grounded",
        "ungrounded": "🔴 Ungrounded — treat with caution",
        "refused": "⚪ Refused (low retrieval confidence)",
    }.get(verdict, verdict)


def render_report(payload: dict):
    ev = payload["evaluation"]
    tm = payload["timings"]
    cols = st.columns(4)
    cols[0].markdown(f"**Verdict**\n\n### {verdict_badge(ev['verdict'])}")
    cols[1].metric("Faithfulness", f"{ev['faithfulness']:.2f}")
    cols[2].metric("Retrieval confidence", f"{ev['retrieval_confidence']:.2f}")
    cols[3].metric("Latency", f"{tm['total_ms']:.0f} ms")
    st.caption(
        f"retrieval {tm['retrieval_ms']:.0f} ms · generation {tm['generation_ms']:.0f} ms · "
        f"verification {tm['evaluation_ms']:.0f} ms · mode: {payload['mode']}"
    )


def render_sources(sources: list[dict]):
    if not sources:
        return
    with st.expander(f"📚 Sources ({len(sources)})"):
        for s in sources:
            st.markdown(
                f"**[{s['citation']}] {s['doc_name']}** · "
                f"similarity {s['similarity']:.2f} · "
                f"BM25 rank {s['bm25_rank'] or '—'} · vector rank {s['vector_rank'] or '—'}"
            )
            st.text(s["text"][:600] + ("…" if len(s["text"]) > 600 else ""))
            st.divider()


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("🛡️ VeriRAG")
    st.caption("Self-verifying RAG: hybrid retrieval, hallucination scoring, confidence gating.")

    try:
        health = api_get("/health")
        backend_up = True
    except Exception:
        backend_up = False
        st.error(f"Backend unreachable at {API_URL}. Start it with:\n\n`uvicorn backend.main:app`")

    if backend_up:
        mode_label = (
            f"🤖 LLM mode · {health['model']}" if health["mode"] == "llm"
            else "📄 Extractive mode (no LLM available — offline)"
        )
        st.info(
            f"{mode_label}\n\n"
            f"🗄️ Storage: {health.get('storage', 'json-file')}\n\n"
            f"{health['documents']} docs · {health['chunks']} chunks indexed"
        )

        st.subheader("Add documents")
        uploaded = st.file_uploader(
            "Upload .txt / .md / .pdf", type=["txt", "md", "pdf"], accept_multiple_files=True
        )
        if uploaded and st.button("Ingest files", use_container_width=True):
            for f in uploaded:
                try:
                    doc = api_post("/documents/upload", files={"file": (f.name, f.getvalue())})
                    st.success(f"{doc['name']}: {doc['num_chunks']} chunks")
                except requests.HTTPError as e:
                    st.error(f"{f.name}: {e.response.text}")
            st.rerun()

        st.subheader("Indexed documents")
        docs = api_get("/documents")
        if not docs:
            st.caption("Nothing indexed yet — upload files or run `python scripts_seed.py`.")
        for d in docs:
            c1, c2 = st.columns([4, 1])
            c1.write(f"**{d['name']}** · {d['num_chunks']} chunks")
            if c2.button("🗑", key=f"del-{d['id']}"):
                requests.delete(f"{API_URL}/documents/{d['id']}", timeout=30)
                st.rerun()

        top_k = st.slider("Chunks to retrieve (top-k)", 1, 10, 4)

# --------------------------------------------------------------------- tabs
tab_chat, tab_analytics = st.tabs(["💬 Chat", "📊 Analytics"])

with tab_chat:
    if "history" not in st.session_state:
        st.session_state.history = []

    for turn in st.session_state.history:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            if turn["role"] == "assistant" and turn.get("meta"):
                render_report(turn["meta"])
                render_sources(turn["meta"].get("sources", []))

    question = st.chat_input("Ask a question about the indexed documents…")
    if question and backend_up:
        st.session_state.history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            sources: list[dict] = []
            meta: dict = {}

            def token_gen():
                for event, data in sse_events(question, top_k):
                    if event == "sources":
                        sources.extend(data["sources"])
                    elif event == "token":
                        yield data["text"]
                    elif event == "done":
                        meta.update(data)

            try:
                answer = st.write_stream(token_gen())
            except requests.RequestException as e:
                st.error(f"Query failed: {e}")
                answer = None

            if answer is not None and meta:
                meta["sources"] = sources
                render_report(meta)
                render_sources(sources)
                st.session_state.history.append(
                    {"role": "assistant", "content": answer, "meta": meta}
                )

with tab_analytics:
    if backend_up:
        m = api_get("/metrics")
        if m["total_queries"] == 0:
            st.caption("No queries yet — ask something in the Chat tab first.")
        else:
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Total queries", m["total_queries"])
            k2.metric("Refused (gated)", m["gated_queries"])
            k3.metric("Avg faithfulness", f"{m['avg_faithfulness']:.2f}" if m["avg_faithfulness"] is not None else "—")
            k4.metric("Avg latency", f"{m['avg_latency_ms']:.0f} ms" if m["avg_latency_ms"] is not None else "—")
            k5.metric("p95 latency", f"{m['p95_latency_ms']:.0f} ms" if m["p95_latency_ms"] is not None else "—")

            df = pd.DataFrame(m["recent"])
            if not df.empty:
                df["time"] = pd.to_datetime(df["ts"], unit="s").dt.strftime("%H:%M:%S")

                st.subheader("Latency by stage (recent queries)")
                stage_df = df[["time", "retrieval_ms", "generation_ms", "evaluation_ms"]].set_index("time")
                st.bar_chart(stage_df)

                st.subheader("Faithfulness over time")
                st.line_chart(df.set_index("time")[["faithfulness", "retrieval_confidence"]])

                st.subheader("Recent queries")
                st.dataframe(
                    df[["time", "question", "verdict", "faithfulness", "retrieval_confidence", "total_ms", "mode"]],
                    use_container_width=True,
                    hide_index=True,
                )
