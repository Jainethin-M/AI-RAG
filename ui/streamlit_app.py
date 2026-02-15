from __future__ import annotations

import json
from typing import Any, Dict, Optional

import streamlit as st
from dotenv import load_dotenv

from ui.ui_utils import backend_url_default, get_text, logger, post_file, post_json

load_dotenv(override=False)

st.set_page_config(page_title="RAG Knowledge Assistant", layout="wide")


def _init_state():
    if "last_response" not in st.session_state:
        st.session_state.last_response = None
    if "backend_url" not in st.session_state:
        st.session_state.backend_url = backend_url_default()


_init_state()

st.title("RAG Knowledge Assistant (Docs → Q&A with citations)")

with st.sidebar:
    st.header("Settings")

    backend_url = st.text_input("Backend URL", value=st.session_state.backend_url)
    st.session_state.backend_url = backend_url.rstrip("/")

    # Per-request overrides (backend also has defaults via .env)
    top_k = st.number_input("TOP_K (per request)", min_value=1, max_value=20, value=5, step=1)
    hybrid = st.toggle("Hybrid search (BM25 + vector)", value=True)

    st.divider()
    st.subheader("Feedback export")
    if st.button("Export feedback (JSONL)"):
        try:
            url = f"{st.session_state.backend_url}/feedback/export?format=jsonl"
            text = get_text(url)
            st.download_button("Download feedback.jsonl", data=text, file_name="feedback.jsonl", mime="text/plain")
        except Exception as e:
            st.error(f"Export failed: {e}")

    st.divider()
    if st.button("Check backend health"):
        try:
            health = post_json(f"{st.session_state.backend_url}/health", payload={})  # will 405; use GET differently
        except Exception:
            try:
                import requests
                r = requests.get(f"{st.session_state.backend_url}/health", timeout=10)
                st.write(r.json())
            except Exception as e:
                st.error(f"Health check failed: {e}")


tab_upload, tab_ask, tab_docs = st.tabs(["Upload & Ingest", "Ask Questions", "Docs"])

with tab_upload:
    st.subheader("Upload documents")
    st.caption("Supported: PDF, HTML, Markdown")

    uploaded = st.file_uploader(
        "Choose files",
        type=["pdf", "html", "htm", "md", "markdown"],
        accept_multiple_files=True,
    )

    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("Ingest uploaded files", disabled=not uploaded):
            for f in uploaded or []:
                try:
                    logger.debug("ui.ingest_upload_start", extra={"filename": f.name, "bytes": len(f.getvalue())})
                    resp = post_file(f"{st.session_state.backend_url}/ingest/upload", f.getvalue(), f.name)
                    st.success(f"Ingested {f.name}: {resp.get('chunks_added')} chunks")
                    st.json(resp)
                except Exception as e:
                    st.error(f"Failed to ingest {f.name}: {e}")

    with col2:
        st.write("Quick demo: ingest the local `sample_docs/` folder on the backend machine.")
        if st.button("Ingest ./sample_docs (server-side)"):
            try:
                resp = post_json(f"{st.session_state.backend_url}/ingest/folder", {"path": "sample_docs"})
                st.success(resp.get("message", "done"))
                st.json(resp)
            except Exception as e:
                st.error(f"Folder ingest failed: {e}")

with tab_docs:
    st.subheader("Ingested documents")
    try:
        import requests
        r = requests.get(f"{st.session_state.backend_url}/docs", timeout=20)
        r.raise_for_status()
        data = r.json()
        st.write(f"Documents: {data.get('count', 0)}")
        st.json(data)
    except Exception as e:
        st.error(f"Failed to fetch docs: {e}")

with tab_ask:
    st.subheader("Ask a question (answers come ONLY from retrieved sources)")
    question = st.text_input("Question", value="How many remote work days per week are allowed?")

    ask_col1, ask_col2 = st.columns([1, 2])

    with ask_col1:
        if st.button("Ask"):
            try:
                payload = {"question": question, "top_k": int(top_k), "hybrid_search": bool(hybrid)}
                logger.debug("ui.ask", extra={"question": question, "top_k": top_k, "hybrid": hybrid})
                resp = post_json(f"{st.session_state.backend_url}/query", payload)
                st.session_state.last_response = resp
            except Exception as e:
                st.error(f"Query failed: {e}")

    with ask_col2:
        last = st.session_state.last_response
        if last:
            st.write("### Answer")
            st.markdown(last.get("answer_markdown", ""))

            st.write("### Citations")
            citations = last.get("citations", [])
            if citations:
                for c in citations:
                    parts = [f"**[{c['source_id']}]** `{c['doc_name']}` — chunk `{c['chunk_id']}`"]
                    if c.get("page") is not None:
                        parts.append(f"(page {c['page']})")
                    if c.get("section"):
                        parts.append(f"section “{c['section']}”")
                    st.markdown("- " + " ".join(parts))
            else:
                st.info("No citations returned (likely no docs ingested).")

            with st.expander("Retrieved source chunks (top-k)"):
                for s in last.get("sources", []):
                    header = f"[{s['source_id']}] {s['doc_name']} — {s['chunk_id']}"
                    meta = []
                    if s.get("page") is not None:
                        meta.append(f"page {s['page']}")
                    if s.get("section"):
                        meta.append(f"section “{s['section']}”")
                    if meta:
                        header += " (" + ", ".join(meta) + ")"
                    st.markdown(f"**{header}**")
                    st.caption(f"combined={s['combined_score']:.4f} vector={s['vector_score']:.4f} keyword={s['keyword_score']:.4f}")
                    st.write(s["text"])
                    st.divider()

            st.write("### Feedback")
            comment = st.text_input("Optional comment", key="fb_comment")

            fb_col1, fb_col2 = st.columns([1, 1])
            with fb_col1:
                if st.button("👍 Helpful"):
                    try:
                        payload = {
                            "interaction_id": last["interaction_id"],
                            "rating": 1,
                            "comment": comment,
                            "question": question,
                            "answer_markdown": last.get("answer_markdown", ""),
                            "citations": last.get("citations", []),
                        }
                        resp = post_json(f"{st.session_state.backend_url}/feedback", payload)
                        st.success(resp.get("message", "saved"))
                    except Exception as e:
                        st.error(f"Feedback failed: {e}")

            with fb_col2:
                if st.button("👎 Not helpful"):
                    try:
                        payload = {
                            "interaction_id": last["interaction_id"],
                            "rating": -1,
                            "comment": comment,
                            "question": question,
                            "answer_markdown": last.get("answer_markdown", ""),
                            "citations": last.get("citations", []),
                        }
                        resp = post_json(f"{st.session_state.backend_url}/feedback", payload)
                        st.success(resp.get("message", "saved"))
                    except Exception as e:
                        st.error(f"Feedback failed: {e}")
