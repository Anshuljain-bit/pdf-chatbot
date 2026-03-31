import hashlib
import math
import os
import tempfile
from typing import Dict, List, Tuple

import google.generativeai as genai
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter


load_dotenv()

st.set_page_config(page_title="Advanced PDF Chatbot", layout="wide")


def configure_model() -> genai.GenerativeModel:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        st.error("API key not found. Add GOOGLE_API_KEY to your .env file.")
        st.stop()

    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-2.5-flash")
        model.generate_content("connection test")
        return model
    except Exception as exc:
        st.error(f"Unable to initialize Gemini: {exc}")
        st.info("Make sure your GOOGLE_API_KEY is valid and active.")
        st.stop()


@st.cache_resource(show_spinner=False)
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
    )


def compute_file_hash(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()


def build_document_brief(chunks: List) -> str:
    preview_parts: List[str] = []
    for chunk in chunks[:4]:
        cleaned = " ".join(chunk.page_content.split())
        if cleaned:
            preview_parts.append(cleaned[:600])
    return "\n\n".join(preview_parts)


def summarize_document(model: genai.GenerativeModel, preview_text: str) -> str:
    prompt = f"""
You are summarizing a PDF for a user.
Create:
1. A 3-4 sentence summary
2. Four concise bullet highlights
3. Three useful questions the user can ask next

Only use the material below.

Document preview:
{preview_text}
"""
    response = model.generate_content(prompt)
    return response.text.strip()


@st.cache_resource(show_spinner=False)
def process_pdf(file_bytes: bytes, file_name: str, chunk_size: int, chunk_overlap: int) -> Dict:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(file_bytes)
        temp_path = temp_file.name

    try:
        loader = PyPDFLoader(temp_path)
        documents = loader.load()
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No readable text found in the PDF.")

    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)

    full_text = " ".join(doc.page_content for doc in documents)
    words = full_text.split()
    page_numbers = {
        int(doc.metadata.get("page", 0)) + 1
        for doc in documents
        if isinstance(doc.metadata.get("page", 0), int)
    }
    average_chunk_words = math.ceil(
        sum(len(doc.page_content.split()) for doc in chunks) / max(len(chunks), 1)
    )

    return {
        "file_name": file_name,
        "documents": documents,
        "chunks": chunks,
        "vectorstore": vectorstore,
        "stats": {
            "pages": max(page_numbers) if page_numbers else len(documents),
            "chunks": len(chunks),
            "words": len(words),
            "avg_chunk_words": average_chunk_words,
            "preview": build_document_brief(chunks),
        },
    }


def reset_chat_state(document_key: str) -> None:
    if st.session_state.get("active_document_key") != document_key:
        st.session_state.active_document_key = document_key
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "The document is ready. Ask a question, request a summary, or inspect the source chunks.",
            }
        ]
        st.session_state.last_sources = []
        st.session_state.document_summary = ""


def format_sources(results: List[Tuple]) -> List[Dict]:
    formatted = []
    for doc, score in results:
        page_number = doc.metadata.get("page", 0)
        if isinstance(page_number, int):
            page_number += 1
        formatted.append(
            {
                "page": page_number,
                "score": float(score),
                "content": doc.page_content.strip(),
            }
        )
    return formatted


def answer_question(
    model: genai.GenerativeModel,
    vectorstore: FAISS,
    question: str,
    chat_history: List[Dict[str, str]],
    top_k: int,
) -> Tuple[str, List[Dict]]:
    results = vectorstore.similarity_search_with_score(question, k=top_k)
    source_payload = format_sources(results)
    context_blocks = [f"[Page {source['page']}] {source['content']}" for source in source_payload]
    recent_history = "\n".join(
        f"{item['role'].title()}: {item['content']}" for item in chat_history[-4:]
    )

    prompt = f"""
You are a document-grounded assistant.
Answer using only the retrieved document context.
If the answer is missing or uncertain, clearly say that the answer could not be found in the uploaded document.
When possible, cite the page numbers you used.
Keep the answer clear and helpful.

Recent chat:
{recent_history}

Retrieved context:
{os.linesep.join(context_blocks)}

User question:
{question}
"""

    response = model.generate_content(prompt)
    return response.text.strip(), source_payload


def render_sidebar(stats: Dict) -> Tuple[int, bool]:
    with st.sidebar:
        st.header("Controls")
        top_k = st.slider("Retrieved chunks", min_value=2, max_value=8, value=4)
        generate_summary = st.button("Generate document summary", use_container_width=True)
        if st.button("Reset chat", use_container_width=True):
            st.session_state.messages = [
                {
                    "role": "assistant",
                    "content": "Chat reset complete. Ask a fresh question about the current PDF.",
                }
            ]
            st.session_state.last_sources = []
            st.rerun()

        st.divider()
        st.subheader("Document insights")
        st.metric("Pages", stats["pages"])
        st.metric("Chunks", stats["chunks"])
        st.metric("Words", stats["words"])
        st.metric("Avg chunk words", stats["avg_chunk_words"])

    return top_k, generate_summary


def main() -> None:
    st.title("Advanced PDF Chatbot")
    st.caption("Chat with a PDF using grounded retrieval, cached indexing, and source-aware answers.")

    model = configure_model()
    uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

    if not uploaded_file:
        st.info("Upload a PDF to start chatting with your document.")
        return

    file_bytes = uploaded_file.getvalue()
    document_key = compute_file_hash(file_bytes)
    reset_chat_state(document_key)

    with st.status("Processing document...", expanded=True) as status:
        st.write("Reading PDF and building the vector index")
        processed = process_pdf(file_bytes, uploaded_file.name, 1200, 200)
        status.update(label="Document ready", state="complete", expanded=False)

    top_k, generate_summary = render_sidebar(processed["stats"])

    summary_col, stats_col = st.columns([2, 1])
    with summary_col:
        st.subheader("Document overview")
        if generate_summary and not st.session_state.get("document_summary"):
            with st.spinner("Generating summary..."):
                st.session_state.document_summary = summarize_document(
                    model,
                    processed["stats"]["preview"],
                )

        if st.session_state.get("document_summary"):
            st.markdown(st.session_state.document_summary)
        else:
            st.write("Use the sidebar to generate a quick summary and suggested next questions.")

    with stats_col:
        st.subheader("Current document")
        st.write(f"File: `{processed['file_name']}`")
        st.write(f"Indexed chunks: `{processed['stats']['chunks']}`")
        st.write(f"Retrieved per question: `{top_k}`")

    st.divider()
    st.subheader("Chat")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_question = st.chat_input("Ask something about this PDF")
    if user_question:
        st.session_state.messages.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Searching the document and drafting an answer..."):
                answer, sources = answer_question(
                    model,
                    processed["vectorstore"],
                    user_question,
                    st.session_state.messages,
                    top_k,
                )
                st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.session_state.last_sources = sources

    if st.session_state.get("last_sources"):
        with st.expander("View retrieved source chunks", expanded=False):
            for index, source in enumerate(st.session_state["last_sources"], start=1):
                st.markdown(
                    f"**Source {index}** | Page: `{source['page']}` | Similarity score: `{source['score']:.4f}`"
                )
                st.info(source["content"])


if __name__ == "__main__":
    main()
