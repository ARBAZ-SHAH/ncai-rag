from __future__ import annotations

from io import BytesIO
import hashlib

import streamlit as st

from src.config import get_settings
from src.rag_pipeline import ProcessedDocument, answer_query, process_pdf


st.set_page_config(
    page_title="NCAI RAG PDF Chatbot",
    layout="centered",
)


def _file_hash(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()


def _reset_answer_state() -> None:
    st.session_state.pop("last_question", None)
    st.session_state.pop("last_result", None)


def _store_document(document: ProcessedDocument, file_hash: str) -> None:
    st.session_state["document"] = document
    st.session_state["file_hash"] = file_hash
    _reset_answer_state()


st.title("NCAI RAG PDF Chatbot")
st.write(
    "Upload a PDF, ask a question, and get an answer grounded only in the uploaded document."
)

settings = get_settings()
if not settings.groq_api_key:
    st.warning(
        "GROQ_API_KEY is not set. Add it to your local .env file or Render environment variables before asking questions."
    )

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"], accept_multiple_files=False)

if uploaded_file is not None:
    pdf_bytes = uploaded_file.getvalue()
    current_hash = _file_hash(pdf_bytes)

    if st.session_state.get("file_hash") != current_hash:
        with st.spinner("Extracting text, splitting chunks, and building the in-memory index..."):
            try:
                document = process_pdf(BytesIO(pdf_bytes), file_name=uploaded_file.name)
                _store_document(document, current_hash)
            except Exception as exc:
                st.session_state.pop("document", None)
                st.session_state.pop("file_hash", None)
                _reset_answer_state()
                st.error(f"Could not process this PDF: {exc}")

document = st.session_state.get("document")

if document:
    st.success(
        f"Indexed {len(document.pages)} page(s) into {len(document.chunks)} chunk(s) from {document.file_name}."
    )
else:
    st.info("Upload a readable PDF to start asking questions.")

question = st.chat_input(
    "Ask a question about the uploaded PDF",
    disabled=document is None,
)

if question and document:
    st.session_state["last_question"] = question
    with st.spinner("Retrieving relevant chunks and generating an answer..."):
        try:
            st.session_state["last_result"] = answer_query(document, question)
        except Exception as exc:
            st.session_state["last_result"] = None
            st.error(f"Could not generate an answer: {exc}")

last_question = st.session_state.get("last_question")
last_result = st.session_state.get("last_result")

if last_question and last_result:
    with st.chat_message("user"):
        st.write(last_question)

    with st.chat_message("assistant"):
        st.write(last_result.answer)

    with st.expander("Retrieved source chunks"):
        for index, source in enumerate(last_result.sources, start=1):
            st.markdown(
                f"**Source {index} | Page {source.chunk.page_number} | Similarity {source.score:.3f}**"
            )
            st.write(source.chunk.text)
