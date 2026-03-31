import hashlib
import math
import os
import tempfile
from io import BytesIO
from typing import Dict, List, Tuple

import google.generativeai as genai
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from PIL import Image


load_dotenv()

st.set_page_config(page_title="Advanced PDF Chatbot", layout="wide")

SUGGESTED_PROMPTS = [
    "Summarize the document in simple language.",
    "What are the most important points in this file?",
    "List any deadlines, dates, or action items.",
]


class PDFProcessingError(Exception):
    pass


def apply_custom_theme() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&display=swap');

        :root {
            --bg: #f4efe7;
            --panel: rgba(255, 252, 247, 0.78);
            --panel-strong: #fffaf3;
            --ink: #1f2933;
            --muted: #5f6c76;
            --accent: #0f766e;
            --accent-soft: #d5f1ed;
            --line: rgba(20, 31, 43, 0.08);
            --shadow: 0 20px 50px rgba(33, 43, 54, 0.08);
        }

        html, body, [data-testid="stAppViewContainer"] {
            background:
                radial-gradient(circle at top left, rgba(15, 118, 110, 0.16), transparent 28%),
                radial-gradient(circle at top right, rgba(194, 120, 3, 0.10), transparent 25%),
                linear-gradient(180deg, #fbf8f2 0%, var(--bg) 100%);
            color: var(--ink);
            font-family: 'Space Grotesk', sans-serif;
        }

        [data-testid="stHeader"] {
            background: rgba(255,255,255,0);
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(16, 42, 67, 0.96) 0%, rgba(9, 29, 44, 0.98) 100%);
            border-right: 1px solid rgba(255,255,255,0.06);
        }

        [data-testid="stSidebar"] * {
            color: #eef6f5 !important;
            font-family: 'Space Grotesk', sans-serif;
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
            max-width: 1180px;
        }

        h1, h2, h3, p, label, span, div {
            font-family: 'Space Grotesk', sans-serif;
        }

        .hero-shell {
            padding: 1.6rem 1.7rem;
            border-radius: 28px;
            background:
                linear-gradient(135deg, rgba(255,255,255,0.92), rgba(255,248,240,0.85)),
                linear-gradient(135deg, rgba(15,118,110,0.12), rgba(194,120,3,0.08));
            border: 1px solid rgba(255,255,255,0.7);
            box-shadow: var(--shadow);
            margin-bottom: 1.2rem;
        }

        .hero-kicker {
            display: inline-block;
            padding: 0.35rem 0.7rem;
            border-radius: 999px;
            background: rgba(15, 118, 110, 0.10);
            color: var(--accent);
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-bottom: 0.85rem;
        }

        .hero-title {
            font-size: 2.6rem;
            line-height: 1.02;
            font-weight: 700;
            color: #13212f;
            margin: 0 0 0.5rem 0;
        }

        .hero-copy {
            color: var(--muted);
            font-size: 1rem;
            line-height: 1.7;
            max-width: 760px;
            margin: 0;
        }

        .insight-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.9rem;
            margin: 1rem 0 1.4rem;
        }

        .insight-card {
            background: var(--panel);
            backdrop-filter: blur(10px);
            border: 1px solid var(--line);
            border-radius: 22px;
            padding: 1rem 1.05rem;
            box-shadow: var(--shadow);
        }

        .insight-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--muted);
            margin-bottom: 0.35rem;
            font-weight: 700;
        }

        .insight-value {
            font-size: 1.55rem;
            color: #15283b;
            font-weight: 700;
        }

        .panel-card {
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 24px;
            padding: 1.2rem 1.2rem;
            box-shadow: var(--shadow);
        }

        .panel-card h3 {
            margin-top: 0;
        }

        div[data-testid="stChatMessage"] {
            background: rgba(255, 252, 247, 0.72);
            border: 1px solid var(--line);
            border-radius: 22px;
            padding: 0.45rem 0.7rem;
            box-shadow: 0 10px 30px rgba(25, 35, 45, 0.05);
        }

        div[data-testid="stChatInput"] {
            background: rgba(255,255,255,0.9);
            border: 1px solid var(--line);
            border-radius: 18px;
            box-shadow: var(--shadow);
        }

        .stButton > button {
            border-radius: 14px;
            border: 1px solid rgba(15,118,110,0.18);
            background: linear-gradient(135deg, #0f766e, #155e75);
            color: white;
            font-weight: 700;
            box-shadow: 0 14px 30px rgba(15,118,110,0.18);
        }

        .stDownloadButton > button, .stFileUploader, .stAlert, .stExpander {
            border-radius: 18px;
        }

        @media (max-width: 900px) {
            .hero-title {
                font-size: 2rem;
            }
            .insight-grid {
                grid-template-columns: 1fr;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero() -> None:
    st.markdown(
        """
        <section class="hero-shell">
            <div class="hero-kicker">AI Document Workspace</div>
            <h1 class="hero-title">Professional AI Assistant for Documents</h1>
            <p class="hero-copy">
                Upload contracts, reports, notes, or scanned pages and work with them through a cleaner,
                source-aware AI interface built for fast reading, extraction, and grounded answers.
            </p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_insight_cards(stats: Dict, file_name: str, top_k: int) -> None:
    st.markdown(
        f"""
        <div class="insight-grid">
            <div class="insight-card">
                <div class="insight-label">Current File</div>
                <div class="insight-value">{file_name}</div>
            </div>
            <div class="insight-card">
                <div class="insight-label">Indexed Chunks</div>
                <div class="insight-value">{stats["chunks"]}</div>
            </div>
            <div class="insight-card">
                <div class="insight-label">Retrieval Depth</div>
                <div class="insight-value">{top_k}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_welcome_panel() -> None:
    st.markdown(
        """
        <div class="panel-card">
            <h3>Start With a Document</h3>
            <p>
                Upload a PDF, screenshot, or scanned image to begin. The assistant can summarize content,
                answer questions, highlight important details, and read responses aloud when voice mode is on.
            </p>
            <p>
                Supported files: PDF, PNG, JPG, JPEG, and WEBP.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    st.caption(
        "Built for end users: upload a file, ask a question, review the cited source chunks, and reset the chat anytime."
    )


def render_suggested_prompts() -> str | None:
    st.markdown("**Suggested prompts**")
    prompt_cols = st.columns(len(SUGGESTED_PROMPTS))
    chosen_prompt = None
    for index, prompt in enumerate(SUGGESTED_PROMPTS):
        if prompt_cols[index].button(prompt, use_container_width=True):
            chosen_prompt = prompt
    return chosen_prompt


def configure_model() -> genai.GenerativeModel:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        st.error("API key not found. Add GOOGLE_API_KEY to your .env file.")
        st.stop()

    try:
        genai.configure(api_key=api_key)
        return genai.GenerativeModel("gemini-2.5-flash")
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
    try:
        response = model.generate_content(prompt)
    except Exception as exc:
        return format_model_error(exc)
    return response.text.strip()


def format_model_error(exc: Exception) -> str:
    error_text = str(exc)
    if "429" in error_text or "quota" in error_text.lower():
        return (
            "Gemini quota exceeded. Wait a bit and try again, or use a new API key/project "
            "with available quota."
        )
    if "API_KEY_INVALID" in error_text or "expired" in error_text.lower():
        return "Gemini API key is invalid or expired. Update GOOGLE_API_KEY in your .env file."
    return f"Gemini request failed: {error_text}"


@st.cache_resource(show_spinner=False)
def build_vectorstore_from_documents(documents: List[Document], file_name: str) -> Dict:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(documents)

    if not chunks:
        raise PDFProcessingError(
            "Text could not be extracted from this file. Try another file or run OCR on it first."
        )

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


def convert_image_to_pdf_bytes(file_bytes: bytes) -> bytes:
    with Image.open(BytesIO(file_bytes)) as image:
        rgb_image = image.convert("RGB")
        pdf_buffer = BytesIO()
        rgb_image.save(pdf_buffer, format="PDF")
    return pdf_buffer.getvalue()


@st.cache_resource(show_spinner=False)
def process_image(file_bytes: bytes, file_name: str, mime_type: str) -> Dict:
    pdf_bytes = convert_image_to_pdf_bytes(file_bytes)
    with Image.open(BytesIO(file_bytes)) as image:
        prompt = """
Extract all readable text from this document image.
Preserve headings, lists, and important numeric values.
Return only the extracted text with light formatting.
"""
        ocr_model = genai.GenerativeModel("gemini-2.5-flash")
        try:
            response = ocr_model.generate_content([prompt, image.copy()])
        except Exception as exc:
            raise PDFProcessingError(format_model_error(exc)) from exc

    extracted_text = (response.text or "").strip()
    if not extracted_text:
        raise PDFProcessingError(
            "No readable text could be extracted from this image. Try a clearer image."
        )

    documents = [
        Document(
            page_content=extracted_text,
            metadata={
                "page": 0,
                "source": file_name,
                "input_type": "image",
                "converted_pdf_bytes": len(pdf_bytes),
                "mime_type": mime_type,
            },
        )
    ]
    return build_vectorstore_from_documents(documents, file_name)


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

    readable_documents = [
        doc for doc in documents if doc.page_content and doc.page_content.strip()
    ]
    if not readable_documents:
        raise PDFProcessingError(
            "This PDF does not contain selectable text. It is likely a scanned or image-only PDF."
        )

    return build_vectorstore_from_documents(readable_documents, file_name)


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
        st.session_state.last_spoken_answer = ""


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

    try:
        response = model.generate_content(prompt)
    except Exception as exc:
        return format_model_error(exc), source_payload
    return response.text.strip(), source_payload


def render_sidebar(stats: Dict) -> Tuple[int, bool, bool]:
    with st.sidebar:
        st.header("Controls")
        top_k = st.slider("Retrieved chunks", min_value=2, max_value=8, value=4)
        generate_summary = st.button("Generate document summary", use_container_width=True)
        voice_mode = st.checkbox("Enable voice assistant", value=False)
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

    return top_k, generate_summary, voice_mode


def speak_answer(answer_text: str) -> None:
    sanitized = (
        answer_text.replace("\\", "\\\\")
        .replace("`", "\\`")
        .replace("</", "<\\/")
    )
    components.html(
        f"""
        <script>
        const text = `{sanitized}`;
        window.speechSynthesis.cancel();
        const utterance = new SpeechSynthesisUtterance(text);
        utterance.rate = 1;
        utterance.pitch = 1;
        utterance.volume = 1;
        window.speechSynthesis.speak(utterance);
        </script>
        """,
        height=0,
    )


def main() -> None:
    apply_custom_theme()
    render_hero()

    model = configure_model()
    uploaded_file = st.file_uploader("Upload a PDF or image", type=["pdf", "png", "jpg", "jpeg", "webp"])

    if not uploaded_file:
        render_welcome_panel()
        render_footer()
        return

    file_bytes = uploaded_file.getvalue()
    document_key = compute_file_hash(file_bytes)
    reset_chat_state(document_key)

    with st.status("Processing document...", expanded=True) as status:
        st.write("Reading the file and building the vector index")
        try:
            extension = os.path.splitext(uploaded_file.name)[1].lower()
            if extension == ".pdf":
                processed = process_pdf(file_bytes, uploaded_file.name, 1200, 200)
            else:
                st.write("Converting image to PDF and extracting text with Gemini")
                processed = process_image(file_bytes, uploaded_file.name, uploaded_file.type or "image/png")
        except PDFProcessingError as exc:
            status.update(label="Could not read document text", state="error", expanded=True)
            st.error(str(exc))
            st.info(
                "Tip: text PDFs work best. For images, use a clear scan with readable text. "
                "For scanned PDFs, convert them to images or run OCR first."
            )
            st.stop()
        except Exception as exc:
            status.update(label="Document processing failed", state="error", expanded=True)
            st.error(f"Unexpected document processing error: {exc}")
            st.stop()
        status.update(label="Document ready", state="complete", expanded=False)

    top_k, generate_summary, voice_mode = render_sidebar(processed["stats"])
    render_insight_cards(processed["stats"], processed["file_name"], top_k)

    summary_col, stats_col = st.columns([2, 1])
    with summary_col:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.subheader("Document Overview")
        if generate_summary and not st.session_state.get("document_summary"):
            with st.spinner("Generating summary..."):
                st.session_state.document_summary = summarize_document(
                    model,
                    processed["stats"]["preview"],
                )

        if st.session_state.get("document_summary"):
            st.markdown(st.session_state.document_summary)
        else:
            st.write("Use the sidebar to generate a quick executive summary and suggested follow-up questions.")
        st.markdown("</div>", unsafe_allow_html=True)

    with stats_col:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.subheader("Workspace Snapshot")
        st.write(f"File: `{processed['file_name']}`")
        st.write(f"Pages detected: `{processed['stats']['pages']}`")
        st.write(f"Word estimate: `{processed['stats']['words']}`")
        st.write(f"Voice mode: `{'On' if voice_mode else 'Off'}`")
        st.markdown("</div>", unsafe_allow_html=True)

    st.divider()
    st.subheader("AI Assistant")
    selected_prompt = render_suggested_prompts()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_question = st.chat_input("Ask AI Assistant about your file")
    if not user_question and selected_prompt:
        user_question = selected_prompt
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
        if voice_mode and st.session_state.get("last_spoken_answer") != answer:
            speak_answer(answer)
            st.session_state.last_spoken_answer = answer

    if st.session_state.get("last_sources"):
        with st.expander("View retrieved source chunks", expanded=False):
            for index, source in enumerate(st.session_state["last_sources"], start=1):
                st.markdown(
                    f"**Source {index}** | Page: `{source['page']}` | Similarity score: `{source['score']:.4f}`"
                )
                st.info(source["content"])

    render_footer()


if __name__ == "__main__":
    main()
