import hashlib
import json
import math
import os
import re
import tempfile
from collections import defaultdict
from io import BytesIO
from typing import Any, Dict, List, Optional, Set, Tuple

import google.generativeai as genai
import numpy as np
import pandas as pd
import altair as alt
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

UNKNOWN_RESPONSE = "I don't know based on the provided documents."

SUGGESTED_PROMPTS = [
    "Give me an executive summary across all uploaded documents.",
    "Which sections mention deadlines, timelines, or next steps?",
    "List the top risks and decisions with citations.",
    "Search for mentions of budget, cost, or pricing.",
]

ANSWER_STYLES = {
    "Balanced": "Give a direct, practical answer with short supporting detail.",
    "Concise": "Keep the answer brief and focused on the main point.",
    "Detailed": "Provide a fuller explanation with clear supporting points.",
    "Executive": "Write for a busy professional and emphasize decisions, risks, and takeaways.",
    "Tutor": "Explain clearly, teach the concept, and define jargon when needed.",
}

ANALYSIS_PROMPTS = {
    "Executive brief": """
Create:
1. A 3-4 sentence executive summary
2. Five key takeaways
3. Two likely follow-up questions
Use only the supplied context.
If evidence is missing, say it is not visible in the provided context.
""",
    "Action items": """
List action items, responsibilities, commitments, dates, deadlines, and next steps.
Use bullet points and include citations like [S1] whenever possible.
If none are visible, say so clearly.
""",
    "Key entities": """
Identify important people, teams, companies, products, or concepts.
For each one, include why it matters and cite evidence where possible.
""",
    "Study guide": """
Create a compact study guide with:
1. Core ideas
2. Key definitions
3. Five practice questions with short answers
Use only the supplied context.
""",
}


class DocumentProcessingError(Exception):
    pass


def apply_custom_theme() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&display=swap');

        :root {
            --bg: #f3efe9;
            --panel: rgba(255, 251, 245, 0.82);
            --panel-strong: #fffaf3;
            --ink: #16202a;
            --muted: #566370;
            --accent: #0f766e;
            --accent-2: #b45309;
            --line: rgba(22, 32, 42, 0.09);
            --shadow: 0 18px 48px rgba(17, 24, 39, 0.08);
        }

        html, body, [data-testid="stAppViewContainer"] {
            background:
                radial-gradient(circle at top left, rgba(15, 118, 110, 0.18), transparent 28%),
                radial-gradient(circle at top right, rgba(180, 83, 9, 0.12), transparent 24%),
                linear-gradient(180deg, #faf7f2 0%, var(--bg) 100%);
            color: var(--ink);
            font-family: 'Space Grotesk', sans-serif;
        }

        [data-testid="stHeader"] {
            background: rgba(255, 255, 255, 0);
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(17, 24, 39, 0.98) 0%, rgba(12, 18, 30, 0.98) 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.06);
        }

        [data-testid="stSidebar"] * {
            color: #edf6f4 !important;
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
            padding: 1.7rem 1.8rem;
            border-radius: 30px;
            background:
                linear-gradient(140deg, rgba(255, 255, 255, 0.92), rgba(255, 247, 238, 0.82)),
                linear-gradient(140deg, rgba(15, 118, 110, 0.13), rgba(180, 83, 9, 0.10));
            border: 1px solid rgba(255, 255, 255, 0.75);
            box-shadow: var(--shadow);
            margin-bottom: 1.15rem;
        }

        .hero-kicker {
            display: inline-block;
            padding: 0.34rem 0.72rem;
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
            font-size: 2.55rem;
            line-height: 1.02;
            font-weight: 700;
            color: #142230;
            margin: 0 0 0.5rem 0;
        }

        .hero-copy {
            color: var(--muted);
            font-size: 1rem;
            line-height: 1.72;
            max-width: 790px;
            margin: 0;
        }

        .insight-grid {
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 0.9rem;
            margin: 1rem 0 1.35rem;
        }

        .insight-card {
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 22px;
            padding: 1rem 1.05rem;
            box-shadow: var(--shadow);
            backdrop-filter: blur(10px);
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
            font-size: 1.2rem;
            color: #15283b;
            font-weight: 700;
            line-height: 1.3;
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
            background: rgba(255, 252, 247, 0.8);
            border: 1px solid var(--line);
            border-radius: 22px;
            padding: 0.42rem 0.72rem;
            box-shadow: 0 10px 28px rgba(20, 31, 43, 0.05);
        }

        div[data-testid="stChatInput"] {
            background: rgba(255, 255, 255, 0.9);
            border: 1px solid var(--line);
            border-radius: 18px;
            box-shadow: var(--shadow);
        }

        .stButton > button {
            border-radius: 14px;
            border: 1px solid rgba(15, 118, 110, 0.18);
            background: linear-gradient(135deg, #0f766e, #155e75);
            color: white;
            font-weight: 700;
            box-shadow: 0 14px 28px rgba(15, 118, 110, 0.18);
        }

        .stDownloadButton > button {
            border-radius: 14px;
        }

        .stAlert, .stExpander, .stFileUploader {
            border-radius: 18px;
        }

        @media (max-width: 900px) {
            .hero-title {
                font-size: 2rem;
            }
            .insight-grid {
                grid-template-columns: 1fr 1fr;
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
            <div class="hero-kicker">Agentic Multi-Document Workspace</div>
            <h1 class="hero-title">Interview-Grade PDF Chatbot with Advanced RAG + Evaluation</h1>
            <p class="hero-copy">
                Upload multiple PDFs or scanned images, run recursive or semantic chunking, filter by metadata,
                and let an agent choose whether to search, summarize, or answer.
                Every response is grounded with citations and a confidence score.
            </p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_welcome_panel() -> None:
    st.markdown(
        """
        <div class="panel-card">
            <h3>Start With One or More Files</h3>
            <p>
                Upload multiple PDFs, screenshots, or scanned documents. The workspace will build a shared index
                so you can query across all files at once.
            </p>
            <p>
                Supported formats: PDF, PNG, JPG, JPEG, and WEBP.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_workspace_cards(
    stats: Dict[str, Any],
    file_count: int,
    top_k: int,
    retrieval_mode: str,
    chunking_mode: str,
) -> None:
    st.markdown(
        f"""
        <div class="insight-grid">
            <div class="insight-card">
                <div class="insight-label">Uploaded Files</div>
                <div class="insight-value">{file_count}</div>
            </div>
            <div class="insight-card">
                <div class="insight-label">Pages</div>
                <div class="insight-value">{stats['pages']}</div>
            </div>
            <div class="insight-card">
                <div class="insight-label">Chunking</div>
                <div class="insight-value">{chunking_mode}</div>
            </div>
            <div class="insight-card">
                <div class="insight-label">Retrieval</div>
                <div class="insight-value">{retrieval_mode} / top-{top_k}</div>
            </div>
            <div class="insight-card">
                <div class="insight-label">Read Time</div>
                <div class="insight-value">{stats['reading_minutes']} min</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    st.caption(
        "Grounded mode is enabled: inspect citations, confidence, and source chunks before acting on an answer."
    )


def initialize_workspace_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("last_sources", [])
    st.session_state.setdefault("last_agent_meta", {})
    st.session_state.setdefault("document_summary", "")
    st.session_state.setdefault("summary_sources", [])
    st.session_state.setdefault("summary_confidence", 0.0)
    st.session_state.setdefault("analysis_outputs", {})
    st.session_state.setdefault("last_spoken_answer", "")
    st.session_state.setdefault("processed_workspace_key", "")
    st.session_state.setdefault("processed_workspace", None)
    st.session_state.setdefault("evaluation_input", "")
    st.session_state.setdefault("evaluation_results", None)


def reset_chat_state(workspace_key: str, file_count: int) -> None:
    initialize_workspace_state()
    if st.session_state.get("active_workspace_key") != workspace_key:
        st.session_state.active_workspace_key = workspace_key
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    f"Workspace ready with {file_count} file(s). Ask a question, run a summary, "
                    "or ask the agent to search evidence."
                ),
            }
        ]
        st.session_state.last_sources = []
        st.session_state.last_agent_meta = {}
        st.session_state.document_summary = ""
        st.session_state.summary_sources = []
        st.session_state.summary_confidence = 0.0
        st.session_state.analysis_outputs = {}
        st.session_state.last_spoken_answer = ""
        st.session_state.evaluation_results = None


def clear_workspace_state() -> None:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Workspace reset complete. Ask a fresh question about the selected files.",
        }
    ]
    st.session_state.last_sources = []
    st.session_state.last_agent_meta = {}
    st.session_state.document_summary = ""
    st.session_state.summary_sources = []
    st.session_state.summary_confidence = 0.0
    st.session_state.analysis_outputs = {}
    st.session_state.last_spoken_answer = ""
    st.session_state.evaluation_results = None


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


def format_model_error(exc: Exception) -> str:
    error_text = str(exc)
    if "429" in error_text or "quota" in error_text.lower():
        return (
            "Gemini quota exceeded. Wait a bit and try again, or use an API key/project with available quota."
        )
    if "API_KEY_INVALID" in error_text or "expired" in error_text.lower():
        return "Gemini API key is invalid or expired. Update GOOGLE_API_KEY in your .env file."
    return f"Gemini request failed: {error_text}"


@st.cache_resource(show_spinner=False)
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
    )


def compute_file_hash(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()


def clean_text(text: str) -> str:
    return " ".join(text.split())


def clip_text(text: str, limit: int) -> str:
    normalized = clean_text(text)
    if len(normalized) <= limit:
        return normalized
    return f"{normalized[: limit - 3].rstrip()}..."


def build_workspace_key(
    file_payloads: List[Tuple[str, bytes, str]],
    chunk_size: int,
    chunk_overlap: int,
    chunking_mode: str,
    semantic_threshold: float,
) -> str:
    signatures: List[str] = []
    for index, (name, file_bytes, mime_type) in enumerate(file_payloads):
        signatures.append(f"{index}:{name}:{mime_type}:{compute_file_hash(file_bytes)}")
    settings = f"{chunk_size}:{chunk_overlap}:{chunking_mode}:{semantic_threshold:.2f}"
    return f"{'|'.join(signatures)}::{settings}"


def extract_page_number(doc: Document) -> int:
    page_number = doc.metadata.get("page", 0)
    if isinstance(page_number, int):
        return page_number + 1
    return 1


def extract_source_name(doc: Document) -> str:
    source = doc.metadata.get("source_file") or doc.metadata.get("source") or "Unknown"
    return str(source)


def extract_input_type(doc: Document) -> str:
    value = doc.metadata.get("input_type", "pdf")
    return str(value)


def split_sentences(text: str) -> List[str]:
    normalized = clean_text(text)
    if not normalized:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", normalized)
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    denominator = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    if denominator == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / denominator)


def semantic_chunk_documents(
    documents: List[Document],
    chunk_size: int,
    chunk_overlap: int,
    semantic_threshold: float,
) -> List[Document]:
    embeddings = get_embeddings()
    output_chunks: List[Document] = []
    min_chunk_chars = max(280, chunk_size // 4)

    for doc in documents:
        sentences = split_sentences(doc.page_content)
        if not sentences:
            continue

        if len(sentences) == 1:
            metadata = dict(doc.metadata)
            metadata["chunking"] = "semantic"
            metadata["chunk_index"] = 0
            output_chunks.append(Document(page_content=sentences[0], metadata=metadata))
            continue

        sentence_vectors = np.array(embeddings.embed_documents(sentences), dtype=float)
        current_sentences: List[str] = []
        current_chars = 0
        chunk_index = 0

        for index, sentence in enumerate(sentences):
            sentence_chars = len(sentence) + 1
            if not current_sentences:
                current_sentences = [sentence]
                current_chars = sentence_chars
                continue

            similarity = cosine_similarity(sentence_vectors[index - 1], sentence_vectors[index])
            exceeds_limit = current_chars + sentence_chars > chunk_size
            semantic_break = similarity < semantic_threshold and current_chars >= min_chunk_chars

            if exceeds_limit or semantic_break:
                chunk_text = " ".join(current_sentences).strip()
                if chunk_text:
                    metadata = dict(doc.metadata)
                    metadata["chunking"] = "semantic"
                    metadata["chunk_index"] = chunk_index
                    output_chunks.append(Document(page_content=chunk_text, metadata=metadata))
                    chunk_index += 1

                overlap_sentences: List[str] = []
                if chunk_overlap > 0 and current_sentences:
                    overlap_chars = 0
                    for previous_sentence in reversed(current_sentences):
                        overlap_sentences.insert(0, previous_sentence)
                        overlap_chars += len(previous_sentence) + 1
                        if overlap_chars >= chunk_overlap:
                            break

                current_sentences = overlap_sentences + [sentence]
                current_chars = sum(len(item) + 1 for item in current_sentences)
            else:
                current_sentences.append(sentence)
                current_chars += sentence_chars

        if current_sentences:
            chunk_text = " ".join(current_sentences).strip()
            if chunk_text:
                metadata = dict(doc.metadata)
                metadata["chunking"] = "semantic"
                metadata["chunk_index"] = chunk_index
                output_chunks.append(Document(page_content=chunk_text, metadata=metadata))

    return [chunk for chunk in output_chunks if clean_text(chunk.page_content)]


def recursive_chunk_documents(
    documents: List[Document],
    chunk_size: int,
    chunk_overlap: int,
) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunking"] = "recursive"
        chunk.metadata["chunk_index"] = index
    return [chunk for chunk in chunks if clean_text(chunk.page_content)]


def build_page_text_map(documents: List[Document]) -> Dict[str, Dict[int, str]]:
    page_map: Dict[str, Dict[int, List[str]]] = defaultdict(lambda: defaultdict(list))
    for doc in documents:
        source_name = extract_source_name(doc)
        page = extract_page_number(doc)
        normalized = clean_text(doc.page_content)
        if normalized:
            page_map[source_name][page].append(normalized)

    flattened: Dict[str, Dict[int, str]] = {}
    for source_name, page_groups in page_map.items():
        flattened[source_name] = {
            page_number: "\n\n".join(parts) for page_number, parts in sorted(page_groups.items())
        }
    return flattened


def build_analysis_context(chunks: List[Document], max_chars: int = 24000) -> str:
    if not chunks:
        return ""

    sample_count = min(20, len(chunks))
    step = max(1, math.ceil(len(chunks) / sample_count))
    selected_indices = list(range(0, len(chunks), step))
    if selected_indices and selected_indices[-1] != len(chunks) - 1:
        selected_indices.append(len(chunks) - 1)

    parts: List[str] = []
    used_chars = 0

    for index in selected_indices:
        chunk = chunks[index]
        snippet = clip_text(chunk.page_content, 1200)
        source = extract_source_name(chunk)
        page = extract_page_number(chunk)
        block = f"[{source} | p.{page}] {snippet}"
        projected = used_chars + len(block) + 2
        if projected > max_chars and parts:
            break
        parts.append(block)
        used_chars = projected

    return "\n\n".join(parts)


def assemble_processed_workspace(
    documents: List[Document],
    chunking_mode: str,
    chunk_size: int,
    chunk_overlap: int,
    semantic_threshold: float,
) -> Dict[str, Any]:
    readable_docs = [doc for doc in documents if clean_text(doc.page_content)]
    if not readable_docs:
        raise DocumentProcessingError(
            "Text could not be extracted from the uploaded files. Try clearer files or OCR-first documents."
        )

    if chunking_mode == "Semantic":
        chunks = semantic_chunk_documents(readable_docs, chunk_size, chunk_overlap, semantic_threshold)
    else:
        chunks = recursive_chunk_documents(readable_docs, chunk_size, chunk_overlap)

    if not chunks:
        raise DocumentProcessingError("No readable chunks were generated from the uploaded files.")

    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)

    full_text = " ".join(doc.page_content for doc in readable_docs)
    words = full_text.split()
    pages = [extract_page_number(doc) for doc in readable_docs]
    source_files = sorted({extract_source_name(doc) for doc in readable_docs})
    input_types = sorted({extract_input_type(doc) for doc in readable_docs})
    avg_chunk_words = math.ceil(
        sum(len(clean_text(chunk.page_content).split()) for chunk in chunks) / max(len(chunks), 1)
    )

    return {
        "documents": readable_docs,
        "chunks": chunks,
        "vectorstore": vectorstore,
        "page_texts": build_page_text_map(readable_docs),
        "analysis_context": build_analysis_context(chunks),
        "source_files": source_files,
        "input_types": input_types,
        "stats": {
            "pages": max(pages) if pages else 0,
            "max_page": max(pages) if pages else 0,
            "documents": len(readable_docs),
            "chunks": len(chunks),
            "words": len(words),
            "avg_chunk_words": avg_chunk_words,
            "reading_minutes": max(1, math.ceil(len(words) / 220)),
        },
    }


def convert_image_to_pdf_bytes(file_bytes: bytes) -> bytes:
    with Image.open(BytesIO(file_bytes)) as image:
        rgb_image = image.convert("RGB")
        pdf_buffer = BytesIO()
        rgb_image.save(pdf_buffer, format="PDF")
    return pdf_buffer.getvalue()


def process_pdf_bytes(file_bytes: bytes, file_name: str) -> List[Document]:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(file_bytes)
        temp_path = temp_file.name

    try:
        loader = PyPDFLoader(temp_path)
        loaded_docs = loader.load()
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

    docs: List[Document] = []
    for doc in loaded_docs:
        content = clean_text(doc.page_content)
        if not content:
            continue

        metadata = dict(doc.metadata)
        metadata["source_file"] = file_name
        metadata["source"] = file_name
        metadata["input_type"] = "pdf"
        docs.append(Document(page_content=content, metadata=metadata))

    if not docs:
        raise DocumentProcessingError(
            f"{file_name}: this PDF does not contain selectable text. Use OCR or a text-based PDF."
        )

    return docs


def process_image_bytes(file_bytes: bytes, file_name: str, mime_type: str) -> List[Document]:
    convert_image_to_pdf_bytes(file_bytes)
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
            raise DocumentProcessingError(format_model_error(exc)) from exc

    extracted_text = clean_text(response.text or "")
    if not extracted_text:
        raise DocumentProcessingError(
            f"{file_name}: no readable text could be extracted from this image."
        )

    return [
        Document(
            page_content=extracted_text,
            metadata={
                "page": 0,
                "source": file_name,
                "source_file": file_name,
                "input_type": "image",
                "mime_type": mime_type,
            },
        )
    ]


def process_uploaded_files(
    file_payloads: List[Tuple[str, bytes, str]],
    chunking_mode: str,
    chunk_size: int,
    chunk_overlap: int,
    semantic_threshold: float,
) -> Dict[str, Any]:
    collected_docs: List[Document] = []

    for file_name, file_bytes, mime_type in file_payloads:
        extension = os.path.splitext(file_name)[1].lower()
        if extension == ".pdf":
            docs = process_pdf_bytes(file_bytes, file_name)
        elif extension in {".png", ".jpg", ".jpeg", ".webp"}:
            docs = process_image_bytes(file_bytes, file_name, mime_type)
        else:
            raise DocumentProcessingError(
                f"{file_name}: unsupported file type. Upload PDF, PNG, JPG, JPEG, or WEBP."
            )
        collected_docs.extend(docs)

    return assemble_processed_workspace(
        collected_docs,
        chunking_mode,
        chunk_size,
        chunk_overlap,
        semantic_threshold,
    )


def parse_page_filter(raw_value: str, max_pages: int) -> Tuple[Optional[Set[int]], Optional[str]]:
    cleaned = raw_value.strip()
    if not cleaned:
        return None, None

    selected_pages: Set[int] = set()
    try:
        parts = [part.strip() for part in cleaned.split(",") if part.strip()]
        for part in parts:
            if "-" in part:
                start_text, end_text = part.split("-", maxsplit=1)
                start_page = int(start_text.strip())
                end_page = int(end_text.strip())
                if start_page > end_page:
                    start_page, end_page = end_page, start_page
                selected_pages.update(range(start_page, end_page + 1))
            else:
                selected_pages.add(int(part))
    except ValueError:
        return None, "Use page filters like `2`, `2-5`, or `1, 3, 8-10`."

    if max_pages <= 0:
        return None, "No pages are available for page filtering yet."

    invalid = [page for page in selected_pages if page < 1 or page > max_pages]
    if invalid:
        return None, f"Pages must stay within `1-{max_pages}`."

    return selected_pages, None


def doc_matches_filters(
    doc: Document,
    allowed_sources: Optional[Set[str]],
    allowed_input_types: Optional[Set[str]],
    allowed_pages: Optional[Set[int]],
) -> bool:
    source_name = extract_source_name(doc)
    input_type = extract_input_type(doc)
    page = extract_page_number(doc)

    if allowed_sources is not None and source_name not in allowed_sources:
        return False
    if allowed_input_types is not None and input_type not in allowed_input_types:
        return False
    if allowed_pages is not None and page not in allowed_pages:
        return False
    return True


def retrieve_relevant_chunks(
    vectorstore: FAISS,
    question: str,
    top_k: int,
    retrieval_mode: str,
    allowed_sources: Optional[Set[str]],
    allowed_input_types: Optional[Set[str]],
    allowed_pages: Optional[Set[int]],
) -> List[Tuple[Document, Optional[float]]]:
    fetch_k = max(20, top_k * 6)

    if retrieval_mode == "Diverse (MMR)":
        docs = vectorstore.max_marginal_relevance_search(question, k=fetch_k, fetch_k=fetch_k)
        raw_results: List[Tuple[Document, Optional[float]]] = [(doc, None) for doc in docs]
    else:
        scored = vectorstore.similarity_search_with_score(question, k=fetch_k)
        raw_results = [(doc, float(score)) for doc, score in scored]

    filtered_results = [
        result
        for result in raw_results
        if doc_matches_filters(result[0], allowed_sources, allowed_input_types, allowed_pages)
    ]

    deduped: List[Tuple[Document, Optional[float]]] = []
    seen_keys: Set[str] = set()

    for doc, score in filtered_results:
        source = extract_source_name(doc)
        page = extract_page_number(doc)
        fingerprint = hashlib.sha1(clip_text(doc.page_content, 240).encode("utf-8")).hexdigest()
        dedupe_key = f"{source}:{page}:{fingerprint}"
        if dedupe_key in seen_keys:
            continue
        seen_keys.add(dedupe_key)
        deduped.append((doc, score))
        if len(deduped) >= top_k:
            break

    return deduped


def compute_query_similarities(question: str, docs: List[Document]) -> List[float]:
    if not docs:
        return []

    embeddings = get_embeddings()
    query_vec = np.array(embeddings.embed_query(question), dtype=float)
    doc_texts = [clip_text(doc.page_content, 1800) for doc in docs]
    doc_vectors = np.array(embeddings.embed_documents(doc_texts), dtype=float)

    similarities: List[float] = []
    for vec in doc_vectors:
        similarities.append(max(0.0, cosine_similarity(query_vec, vec)))
    return similarities


def normalize_distance_score(distance: Optional[float]) -> float:
    if distance is None:
        return 0.0
    if distance < 0:
        return 0.0
    return 1.0 / (1.0 + distance)


def format_sources(
    results: List[Tuple[Document, Optional[float]]],
    question: str,
) -> List[Dict[str, Any]]:
    docs = [doc for doc, _ in results]
    similarities = compute_query_similarities(question, docs)

    formatted: List[Dict[str, Any]] = []
    for index, (doc, score) in enumerate(results, start=1):
        similarity = similarities[index - 1] if index - 1 < len(similarities) else 0.0
        formatted.append(
            {
                "id": f"S{index}",
                "source": extract_source_name(doc),
                "input_type": extract_input_type(doc),
                "page": extract_page_number(doc),
                "score": score,
                "similarity": similarity,
                "content": clip_text(doc.page_content, 1600),
            }
        )
    return formatted


def has_citation(answer_text: str) -> bool:
    return bool(re.search(r"\[S\d+\]", answer_text))


def compute_confidence_score(
    sources: List[Dict[str, Any]],
    top_k: int,
    answer_text: str,
) -> float:
    if not sources:
        return 0.0

    semantic_scores = [float(source.get("similarity", 0.0)) for source in sources]
    distance_scores = [normalize_distance_score(source.get("score")) for source in sources]

    semantic_component = float(np.mean(semantic_scores)) if semantic_scores else 0.0
    distance_component = float(np.mean(distance_scores)) if distance_scores else 0.0
    retrieval_component = 0.7 * semantic_component + 0.3 * distance_component

    coverage_component = min(len(sources) / max(top_k, 1), 1.0)
    citation_component = 1.0 if has_citation(answer_text) else 0.0

    score = 0.55 * retrieval_component + 0.30 * coverage_component + 0.15 * citation_component
    return float(max(0.0, min(1.0, score)))


def confidence_band(score: float) -> str:
    if score >= 0.75:
        return "High"
    if score >= 0.50:
        return "Medium"
    return "Low"


def render_suggested_prompts() -> Optional[str]:
    st.markdown("**Suggested prompts**")
    columns = st.columns(len(SUGGESTED_PROMPTS))
    selected_prompt: Optional[str] = None
    for index, prompt in enumerate(SUGGESTED_PROMPTS):
        if columns[index].button(prompt, use_container_width=True):
            selected_prompt = prompt
    return selected_prompt


def render_analysis_actions() -> Optional[str]:
    st.markdown("**Quick analysis tools**")
    labels = list(ANALYSIS_PROMPTS.keys())
    columns = st.columns(len(labels))
    chosen_action: Optional[str] = None
    for index, label in enumerate(labels):
        if columns[index].button(label, use_container_width=True):
            chosen_action = label
    return chosen_action


def extract_json_payload(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None

    candidates = re.findall(r"\{.*?\}", text, flags=re.DOTALL)
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def fallback_agent_action(question: str) -> Tuple[str, str]:
    lower = question.lower()

    summarize_terms = ["summarize", "summary", "overview", "brief", "tldr", "tl;dr"]
    search_terms = ["search", "find", "where", "locate", "mention", "list all", "which page"]

    if any(term in lower for term in summarize_terms):
        return "summarize", "Keyword routing selected summarize."
    if any(term in lower for term in search_terms):
        return "search", "Keyword routing selected search."
    return "answer", "Default routing selected answer."


def decide_agent_action(
    model: genai.GenerativeModel,
    question: str,
    chat_history: List[Dict[str, str]],
) -> Tuple[str, str]:
    recent_history = "\n".join(
        f"{item['role'].title()}: {item['content']}" for item in chat_history[-6:]
    )

    routing_prompt = f"""
You are an intelligent reasoning router for an advanced document assistant agent.
Your task is to analyze the user query and chat history, then choose exactly one tactical action:
- search: The query requires finding specific facts, locating passages, extracting keywords/numbers/mentions, or finding localized evidence.
- summarize: The query asks for an overarching recap, high-level synthesis, list of action items, or generalized theme across the documents.
- answer: The query asks a direct analytical question, comparison, or requires synthesizing an explanation from established knowledge.

Edge Cases:
- If the user greets you or asks for help, select 'answer'.
- If the question contains multiple parts, select 'answer' as it is most versatile.
- Always be highly defensive of hallucinations. If the query asks for something extremely specific, prefer 'search'.

Return strict JSON only:
{{"action": "search|summarize|answer", "reason": "A short reasoning for this choice"}}

Recent chat:
{recent_history}

User query:
{question}
"""

    try:
        response = model.generate_content(routing_prompt)
        parsed = extract_json_payload((response.text or "").strip())
        if parsed:
            action = str(parsed.get("action", "")).strip().lower()
            reason = str(parsed.get("reason", "")).strip()
            if action in {"search", "summarize", "answer"}:
                return action, reason or "Model routing selected this action."
    except Exception:
        pass

    return fallback_agent_action(question)


def build_context_blocks(sources: List[Dict[str, Any]]) -> List[str]:
    blocks: List[str] = []
    for source in sources:
        blocks.append(
            f"[{source['id']} | {source['source']} | p.{source['page']}] {source['content']}"
        )
    return blocks


def enforce_citation_or_unknown(answer_text: str, sources: List[Dict[str, Any]]) -> str:
    cleaned = (answer_text or "").strip()
    if not cleaned:
        return UNKNOWN_RESPONSE

    if cleaned.lower().startswith("i don't know"):
        return UNKNOWN_RESPONSE

    if has_citation(cleaned):
        return cleaned

    if not sources:
        return UNKNOWN_RESPONSE

    fallback_citations = ", ".join(source["id"] for source in sources[:2])
    return f"{cleaned}\n\nCitations: [{fallback_citations}]"


def run_answer_tool(
    model: genai.GenerativeModel,
    vectorstore: FAISS,
    question: str,
    chat_history: List[Dict[str, str]],
    top_k: int,
    answer_style: str,
    retrieval_mode: str,
    allowed_sources: Optional[Set[str]],
    allowed_input_types: Optional[Set[str]],
    allowed_pages: Optional[Set[int]],
) -> Dict[str, Any]:
    retrieved = retrieve_relevant_chunks(
        vectorstore,
        question,
        top_k,
        retrieval_mode,
        allowed_sources,
        allowed_input_types,
        allowed_pages,
    )
    sources = format_sources(retrieved, question)

    if not sources:
        return {
            "action": "answer",
            "answer": UNKNOWN_RESPONSE,
            "sources": [],
            "confidence": 0.0,
        }

    page_scope_text = (
        f"Limit to page numbers {sorted(allowed_pages)}." if allowed_pages else "Use any retrieved page."
    )
    recent_history = "\n".join(
        f"{item['role'].title()}: {item['content']}" for item in chat_history[-6:]
    )
    context_blocks = build_context_blocks(sources)

    prompt = f"""
You are a careful document-grounded assistant.
Rules:
1. Use only the retrieved context.
2. Every factual claim must include one or more citations like [S1].
3. If evidence is missing or weak, reply exactly:
{UNKNOWN_RESPONSE}
4. Do not invent facts, dates, names, or definitions.

Answer style:
{ANSWER_STYLES[answer_style]}

Page scope:
{page_scope_text}

Recent chat:
{recent_history}

Retrieved context:
{os.linesep.join(context_blocks)}

User question:
{question}
"""

    try:
        response = model.generate_content(prompt)
        raw_answer = (response.text or "").strip()
    except Exception as exc:
        raw_answer = format_model_error(exc)

    answer = enforce_citation_or_unknown(raw_answer, sources)
    confidence = compute_confidence_score(sources, top_k, answer)

    if confidence < 0.35 and answer != UNKNOWN_RESPONSE:
        answer = (
            f"{UNKNOWN_RESPONSE}\n\n"
            "I found only weak evidence for this query in the selected document scope."
        )

    return {
        "action": "answer",
        "answer": answer,
        "sources": sources,
        "confidence": confidence,
    }


def run_search_tool(
    vectorstore: FAISS,
    question: str,
    top_k: int,
    retrieval_mode: str,
    allowed_sources: Optional[Set[str]],
    allowed_input_types: Optional[Set[str]],
    allowed_pages: Optional[Set[int]],
) -> Dict[str, Any]:
    retrieved = retrieve_relevant_chunks(
        vectorstore,
        question,
        max(4, top_k),
        retrieval_mode,
        allowed_sources,
        allowed_input_types,
        allowed_pages,
    )
    sources = format_sources(retrieved, question)

    if not sources:
        return {
            "action": "search",
            "answer": UNKNOWN_RESPONSE,
            "sources": [],
            "confidence": 0.0,
        }

    lines = ["I found these relevant passages:"]
    for source in sources:
        snippet = clip_text(source["content"], 220)
        lines.append(
            f"- [{source['id']}] `{source['source']}` p.{source['page']}: {snippet}"
        )

    answer = "\n".join(lines)
    confidence = compute_confidence_score(sources, top_k, answer)

    return {
        "action": "search",
        "answer": answer,
        "sources": sources,
        "confidence": confidence,
    }


def run_summarize_tool(
    model: genai.GenerativeModel,
    vectorstore: FAISS,
    question: str,
    top_k: int,
    retrieval_mode: str,
    allowed_sources: Optional[Set[str]],
    allowed_input_types: Optional[Set[str]],
    allowed_pages: Optional[Set[int]],
) -> Dict[str, Any]:
    summary_query = question or "Provide a high-level summary across the documents."
    retrieved = retrieve_relevant_chunks(
        vectorstore,
        summary_query,
        max(5, top_k),
        retrieval_mode,
        allowed_sources,
        allowed_input_types,
        allowed_pages,
    )
    sources = format_sources(retrieved, summary_query)

    if not sources:
        return {
            "action": "summarize",
            "answer": UNKNOWN_RESPONSE,
            "sources": [],
            "confidence": 0.0,
        }

    context_blocks = build_context_blocks(sources)
    prompt = f"""
You are summarizing uploaded documents.
Use only the supplied retrieved context.

Output format:
1. 3-4 sentence summary
2. 4 concise bullet highlights
3. 2 useful follow-up questions

Rules:
- Every factual line must include citations like [S1].
- If context is insufficient, reply exactly: {UNKNOWN_RESPONSE}

Retrieved context:
{os.linesep.join(context_blocks)}

User request:
{question}
"""

    try:
        response = model.generate_content(prompt)
        raw_answer = (response.text or "").strip()
    except Exception as exc:
        raw_answer = format_model_error(exc)

    answer = enforce_citation_or_unknown(raw_answer, sources)
    confidence = compute_confidence_score(sources, top_k, answer)

    if confidence < 0.35 and answer != UNKNOWN_RESPONSE:
        answer = UNKNOWN_RESPONSE

    return {
        "action": "summarize",
        "answer": answer,
        "sources": sources,
        "confidence": confidence,
    }


def run_agent_turn(
    model: genai.GenerativeModel,
    vectorstore: FAISS,
    question: str,
    chat_history: List[Dict[str, str]],
    top_k: int,
    answer_style: str,
    retrieval_mode: str,
    allowed_sources: Optional[Set[str]],
    allowed_input_types: Optional[Set[str]],
    allowed_pages: Optional[Set[int]],
) -> Dict[str, Any]:
    action, reason = decide_agent_action(model, question, chat_history)

    if action == "search":
        result = run_search_tool(
            vectorstore,
            question,
            top_k,
            retrieval_mode,
            allowed_sources,
            allowed_input_types,
            allowed_pages,
        )
    elif action == "summarize":
        result = run_summarize_tool(
            model,
            vectorstore,
            question,
            top_k,
            retrieval_mode,
            allowed_sources,
            allowed_input_types,
            allowed_pages,
        )
    else:
        result = run_answer_tool(
            model,
            vectorstore,
            question,
            chat_history,
            top_k,
            answer_style,
            retrieval_mode,
            allowed_sources,
            allowed_input_types,
            allowed_pages,
        )

    result["reason"] = reason
    return result


def run_baseline_answer(
    model: genai.GenerativeModel,
    vectorstore: FAISS,
    question: str,
    top_k: int,
    retrieval_mode: str,
    allowed_sources: Optional[Set[str]],
    allowed_input_types: Optional[Set[str]],
    allowed_pages: Optional[Set[int]],
) -> Tuple[str, List[Dict[str, Any]], float]:
    retrieved = retrieve_relevant_chunks(
        vectorstore,
        question,
        top_k,
        retrieval_mode,
        allowed_sources,
        allowed_input_types,
        allowed_pages,
    )
    sources = format_sources(retrieved, question)

    if not sources:
        return UNKNOWN_RESPONSE, [], 0.0

    context_blocks = build_context_blocks(sources)
    prompt = f"""
Answer the user question using the retrieved context.
Provide the best possible answer from available evidence.
If context is sparse, still provide a tentative answer and mention limits.

Retrieved context:
{os.linesep.join(context_blocks)}

Question:
{question}
"""

    try:
        response = model.generate_content(prompt)
        answer = (response.text or "").strip()
    except Exception as exc:
        answer = format_model_error(exc)

    confidence = compute_confidence_score(sources, top_k, answer)
    return answer or UNKNOWN_RESPONSE, sources, confidence


def summarize_document(
    model: genai.GenerativeModel,
    vectorstore: FAISS,
    top_k: int,
    retrieval_mode: str,
    allowed_sources: Optional[Set[str]],
    allowed_input_types: Optional[Set[str]],
    allowed_pages: Optional[Set[int]],
) -> Dict[str, Any]:
    return run_summarize_tool(
        model,
        vectorstore,
        "Provide an executive summary across the selected documents.",
        top_k,
        retrieval_mode,
        allowed_sources,
        allowed_input_types,
        allowed_pages,
    )


def run_document_analysis(
    model: genai.GenerativeModel,
    analysis_name: str,
    analysis_context: str,
) -> str:
    prompt = f"""
You are analyzing uploaded documents.
Use only the supplied context.
Do not invent missing facts.
If something is not visible, say: not visible in the provided context.

Task:
{ANALYSIS_PROMPTS[analysis_name]}

Context:
{analysis_context}
"""
    try:
        response = model.generate_content(prompt)
    except Exception as exc:
        return format_model_error(exc)
    return (response.text or "").strip()


def search_document_chunks(
    chunks: List[Document],
    keyword: str,
    allowed_sources: Optional[Set[str]],
    allowed_input_types: Optional[Set[str]],
    allowed_pages: Optional[Set[int]],
    limit: int = 10,
) -> List[Dict[str, Any]]:
    needle = keyword.strip().lower()
    if not needle:
        return []

    matches: List[Dict[str, Any]] = []

    for chunk in chunks:
        if not doc_matches_filters(chunk, allowed_sources, allowed_input_types, allowed_pages):
            continue

        cleaned = clean_text(chunk.page_content)
        lower_text = cleaned.lower()
        if needle not in lower_text:
            continue

        match_index = lower_text.find(needle)
        start_index = max(0, match_index - 110)
        end_index = min(len(cleaned), match_index + len(needle) + 190)
        snippet = cleaned[start_index:end_index].strip()
        if start_index > 0:
            snippet = f"...{snippet}"
        if end_index < len(cleaned):
            snippet = f"{snippet}..."

        matches.append(
            {
                "source": extract_source_name(chunk),
                "page": extract_page_number(chunk),
                "snippet": snippet,
            }
        )

        if len(matches) >= limit:
            break

    return matches


def tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", clean_text(text).lower())


def lexical_f1(prediction: str, expected: str) -> float:
    pred_tokens = tokenize(prediction)
    exp_tokens = tokenize(expected)

    if not pred_tokens or not exp_tokens:
        return 0.0

    pred_counts: Dict[str, int] = defaultdict(int)
    exp_counts: Dict[str, int] = defaultdict(int)

    for token in pred_tokens:
        pred_counts[token] += 1
    for token in exp_tokens:
        exp_counts[token] += 1

    common = 0
    for token, count in pred_counts.items():
        common += min(count, exp_counts.get(token, 0))

    if common == 0:
        return 0.0

    precision = common / len(pred_tokens)
    recall = common / len(exp_tokens)
    return (2 * precision * recall) / (precision + recall)


def semantic_text_similarity(text_a: str, text_b: str) -> float:
    if not text_a.strip() or not text_b.strip():
        return 0.0

    embeddings = get_embeddings()
    vec_a = np.array(embeddings.embed_query(clip_text(text_a, 2200)), dtype=float)
    vec_b = np.array(embeddings.embed_query(clip_text(text_b, 2200)), dtype=float)
    return max(0.0, cosine_similarity(vec_a, vec_b))


def parse_evaluation_cases(raw_text: str) -> List[Tuple[str, str]]:
    cases: List[Tuple[str, str]] = []
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "||" not in stripped:
            continue
        question, expected = stripped.split("||", maxsplit=1)
        question = question.strip()
        expected = expected.strip()
        if question and expected:
            cases.append((question, expected))
        if len(cases) >= 8:
            break
    return cases


def run_evaluation_suite(
    model: genai.GenerativeModel,
    vectorstore: FAISS,
    cases: List[Tuple[str, str]],
    top_k: int,
    answer_style: str,
    retrieval_mode: str,
    allowed_sources: Optional[Set[str]],
    allowed_input_types: Optional[Set[str]],
    allowed_pages: Optional[Set[int]],
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []

    for question, expected in cases:
        baseline_answer, baseline_sources, baseline_conf = run_baseline_answer(
            model,
            vectorstore,
            question,
            top_k,
            retrieval_mode,
            allowed_sources,
            allowed_input_types,
            allowed_pages,
        )

        agent_result = run_agent_turn(
            model,
            vectorstore,
            question,
            [],
            top_k,
            answer_style,
            retrieval_mode,
            allowed_sources,
            allowed_input_types,
            allowed_pages,
        )

        agent_answer = agent_result["answer"]
        agent_conf = float(agent_result["confidence"])

        baseline_lex = lexical_f1(baseline_answer, expected)
        agent_lex = lexical_f1(agent_answer, expected)

        baseline_sem = semantic_text_similarity(baseline_answer, expected)
        agent_sem = semantic_text_similarity(agent_answer, expected)

        baseline_acc = 0.5 * baseline_lex + 0.5 * baseline_sem
        agent_acc = 0.5 * agent_lex + 0.5 * agent_sem

        baseline_grounding = 1.0 if has_citation(baseline_answer) else 0.0
        agent_grounding = 1.0 if has_citation(agent_answer) else 0.0

        baseline_quality = 0.65 * baseline_acc + 0.20 * baseline_grounding + 0.15 * baseline_conf
        agent_quality = 0.65 * agent_acc + 0.20 * agent_grounding + 0.15 * agent_conf

        winner = "Agent" if agent_quality >= baseline_quality else "Baseline"

        rows.append(
            {
                "Question": question,
                "Expected": expected,
                "Baseline Accuracy": round(baseline_acc * 100, 2),
                "Agent Accuracy": round(agent_acc * 100, 2),
                "Baseline Quality": round(baseline_quality * 100, 2),
                "Agent Quality": round(agent_quality * 100, 2),
                "Winner": winner,
                "Agent Action": agent_result["action"],
                "Agent Confidence": round(agent_conf * 100, 2),
                "Agent Sources": len(agent_result["sources"]),
                "Baseline Sources": len(baseline_sources),
            }
        )

    if not rows:
        return {
            "rows": [],
            "summary": {},
        }

    baseline_acc_avg = float(np.mean([row["Baseline Accuracy"] for row in rows]))
    agent_acc_avg = float(np.mean([row["Agent Accuracy"] for row in rows]))
    baseline_quality_avg = float(np.mean([row["Baseline Quality"] for row in rows]))
    agent_quality_avg = float(np.mean([row["Agent Quality"] for row in rows]))

    return {
        "rows": rows,
        "summary": {
            "baseline_accuracy": baseline_acc_avg,
            "agent_accuracy": agent_acc_avg,
            "baseline_quality": baseline_quality_avg,
            "agent_quality": agent_quality_avg,
            "accuracy_delta": agent_acc_avg - baseline_acc_avg,
            "quality_delta": agent_quality_avg - baseline_quality_avg,
        },
    }


def render_sidebar() -> Tuple[Dict[str, Any], Any]:
    with st.sidebar:
        st.header("Workspace Controls")
        chunking_mode = st.selectbox("Chunking mode", ["Recursive", "Semantic"])
        chunk_size = st.slider("Chunk size", min_value=700, max_value=2200, value=1200, step=100)
        chunk_overlap = st.slider("Chunk overlap", min_value=50, max_value=500, value=200, step=25)
        semantic_threshold = st.slider(
            "Semantic break threshold",
            min_value=0.15,
            max_value=0.95,
            value=0.45,
            step=0.05,
            help="Lower values create fewer, larger semantic chunks. Higher values create more splits.",
            disabled=chunking_mode != "Semantic",
        )

        top_k = st.slider("Top-k retrieval", min_value=2, max_value=12, value=5)
        retrieval_mode = st.selectbox("Retrieval mode", ["Similarity", "Diverse (MMR)"])
        answer_style = st.selectbox("Answer style", list(ANSWER_STYLES.keys()))
        generate_summary = st.button("Generate quick overview", use_container_width=True)
        voice_mode = st.checkbox("Read answers aloud", value=False)
        reset_chat = st.button("Reset workspace", use_container_width=True)
        st.divider()
        metrics_container = st.container()

    return (
        {
            "chunking_mode": chunking_mode,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "semantic_threshold": semantic_threshold,
            "top_k": top_k,
            "retrieval_mode": retrieval_mode,
            "answer_style": answer_style,
            "generate_summary": generate_summary,
            "voice_mode": voice_mode,
            "reset_chat": reset_chat,
        },
        metrics_container,
    )


def render_metadata_filters(processed: Dict[str, Any]) -> Dict[str, Any]:
    with st.sidebar:
        st.subheader("Metadata Filters")
        selected_sources = st.multiselect(
            "Source files",
            processed["source_files"],
            default=processed["source_files"],
        )
        selected_input_types = st.multiselect(
            "Input types",
            processed["input_types"],
            default=processed["input_types"],
        )
        page_filter = st.text_input("Limit to page numbers", placeholder="Example: 1-3, 8")

    return {
        "selected_sources": selected_sources,
        "selected_input_types": selected_input_types,
        "page_filter": page_filter,
    }


def export_chat_markdown(messages: List[Dict[str, str]]) -> str:
    lines = ["# Chat Transcript", ""]
    for message in messages:
        role = "Assistant" if message["role"] == "assistant" else "User"
        lines.append(f"## {role}")
        lines.append("")
        lines.append(message["content"])
        lines.append("")
    return "\n".join(lines)


def speak_answer(answer_text: str) -> None:
    sanitized = answer_text.replace("\\", "\\\\").replace("`", "\\`").replace("</", "<\\/")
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


def prepare_file_payloads(uploaded_files: List[Any]) -> List[Tuple[str, bytes, str]]:
    name_counts: Dict[str, int] = defaultdict(int)
    payloads: List[Tuple[str, bytes, str]] = []

    for uploaded in uploaded_files:
        original_name = uploaded.name or "uploaded_file"
        name_counts[original_name] += 1
        count = name_counts[original_name]

        if count > 1:
            root, ext = os.path.splitext(original_name)
            file_name = f"{root}_{count}{ext}"
        else:
            file_name = original_name

        payloads.append((file_name, uploaded.getvalue(), uploaded.type or "application/pdf"))

    return payloads


def main() -> None:
    apply_custom_theme()
    render_hero()
    initialize_workspace_state()

    controls, sidebar_metrics = render_sidebar()
    model = configure_model()
    uploaded_files = st.file_uploader(
        "Upload one or more PDFs/images",
        type=["pdf", "png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
    )

    if not uploaded_files:
        render_welcome_panel()
        render_footer()
        return

    file_payloads = prepare_file_payloads(uploaded_files)
    workspace_key = build_workspace_key(
        file_payloads,
        controls["chunk_size"],
        controls["chunk_overlap"],
        controls["chunking_mode"],
        controls["semantic_threshold"],
    )

    if st.session_state.get("processed_workspace_key") != workspace_key:
        with st.status("Processing files...", expanded=True) as status:
            try:
                for file_name, _, _ in file_payloads:
                    st.write(f"Indexing `{file_name}`")

                processed = process_uploaded_files(
                    file_payloads,
                    controls["chunking_mode"],
                    controls["chunk_size"],
                    controls["chunk_overlap"],
                    controls["semantic_threshold"],
                )
            except DocumentProcessingError as exc:
                status.update(label="Could not process files", state="error", expanded=True)
                st.error(str(exc))
                st.info(
                    "Tip: text PDFs work best. For images, use clear scans. For scanned PDFs, run OCR first."
                )
                st.stop()
            except Exception as exc:
                status.update(label="Processing failed", state="error", expanded=True)
                st.error(f"Unexpected processing error: {exc}")
                st.stop()

            status.update(label="Workspace ready", state="complete", expanded=False)

        st.session_state.processed_workspace = processed
        st.session_state.processed_workspace_key = workspace_key

    processed = st.session_state.get("processed_workspace")
    if not processed:
        st.error("Workspace could not be initialized.")
        st.stop()

    reset_chat_state(workspace_key, len(processed["source_files"]))

    metadata_filters = render_metadata_filters(processed)
    selected_sources = metadata_filters["selected_sources"]
    selected_input_types = metadata_filters["selected_input_types"]

    if not selected_sources:
        st.sidebar.warning("No source files selected. Retrieval will return no results.")
    if not selected_input_types:
        st.sidebar.warning("No input types selected. Retrieval will return no results.")

    allowed_sources = set(selected_sources) if selected_sources else set()
    allowed_input_types = set(selected_input_types) if selected_input_types else set()

    allowed_pages, page_error = parse_page_filter(
        metadata_filters["page_filter"],
        processed["stats"]["max_page"],
    )
    if page_error:
        st.sidebar.warning(page_error)

    if controls["reset_chat"]:
        clear_workspace_state()
        st.rerun()

    with sidebar_metrics:
        st.subheader("Workspace insights")
        st.metric("Files", len(processed["source_files"]))
        st.metric("Pages", processed["stats"]["pages"])
        st.metric("Chunks", processed["stats"]["chunks"])
        st.metric("Words", processed["stats"]["words"])
        st.metric("Avg chunk words", processed["stats"]["avg_chunk_words"])

    render_workspace_cards(
        processed["stats"],
        len(processed["source_files"]),
        controls["top_k"],
        controls["retrieval_mode"],
        controls["chunking_mode"],
    )

    top_col, side_col = st.columns([2.1, 1])

    with top_col:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.subheader("Quick Overview")
        if controls["generate_summary"]:
            with st.spinner("Generating grounded summary..."):
                summary_result = summarize_document(
                    model,
                    processed["vectorstore"],
                    controls["top_k"],
                    controls["retrieval_mode"],
                    allowed_sources if selected_sources else set(),
                    allowed_input_types if selected_input_types else set(),
                    allowed_pages if not page_error else None,
                )
                st.session_state.document_summary = summary_result["answer"]
                st.session_state.summary_sources = summary_result["sources"]
                st.session_state.summary_confidence = summary_result["confidence"]

        if st.session_state.get("document_summary"):
            st.markdown(st.session_state.document_summary)
            summary_conf = float(st.session_state.get("summary_confidence", 0.0))
            st.caption(
                f"Summary confidence: {summary_conf * 100:.1f}% ({confidence_band(summary_conf)})"
            )
        else:
            st.write("Use the sidebar to generate a grounded overview for the selected document scope.")
        st.markdown("</div>", unsafe_allow_html=True)

    with side_col:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.subheader("Snapshot")
        st.write(f"Files: `{len(processed['source_files'])}`")
        st.write(f"Pages detected: `{processed['stats']['pages']}`")
        st.write(f"Indexed chunks: `{processed['stats']['chunks']}`")
        st.write(f"Retrieval mode: `{controls['retrieval_mode']}`")
        st.write(f"Voice mode: `{'On' if controls['voice_mode'] else 'Off'}`")
        if allowed_pages:
            st.write(f"Page scope: `{', '.join(str(page) for page in sorted(allowed_pages))}`")
        else:
            st.write("Page scope: `All pages`")
        st.markdown("</div>", unsafe_allow_html=True)

    tabs = st.tabs(["Chat", "Analysis Lab", "Explorer", "Evaluation"])
    chat_tab, analysis_tab, explorer_tab, evaluation_tab = tabs

    with chat_tab:
        selected_prompt = render_suggested_prompts()

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        user_question = st.chat_input("Ask something across the selected files")
        if not user_question and selected_prompt:
            user_question = selected_prompt

        if user_question:
            st.session_state.messages.append({"role": "user", "content": user_question})
            with st.chat_message("user"):
                st.markdown(user_question)

            with st.chat_message("assistant"):
                with st.spinner("Agent is deciding and retrieving evidence..."):
                    agent_result = run_agent_turn(
                        model,
                        processed["vectorstore"],
                        user_question,
                        st.session_state.messages,
                        controls["top_k"],
                        controls["answer_style"],
                        controls["retrieval_mode"],
                        allowed_sources if selected_sources else set(),
                        allowed_input_types if selected_input_types else set(),
                        allowed_pages if not page_error else None,
                    )

                    answer = agent_result["answer"]
                    st.markdown(answer)

                    confidence = float(agent_result["confidence"])
                    st.caption(
                        f"Agent action: {agent_result['action'].title()} | "
                        f"Confidence: {confidence * 100:.1f}% ({confidence_band(confidence)})"
                    )

            st.session_state.messages.append({"role": "assistant", "content": answer})
            st.session_state.last_sources = agent_result["sources"]
            st.session_state.last_agent_meta = {
                "action": agent_result["action"],
                "reason": agent_result.get("reason", ""),
                "confidence": agent_result["confidence"],
            }

            if controls["voice_mode"] and st.session_state.get("last_spoken_answer") != answer:
                speak_answer(answer)
                st.session_state.last_spoken_answer = answer

        transcript = export_chat_markdown(st.session_state.messages)
        st.download_button(
            "Download chat transcript",
            data=transcript,
            file_name="multi-doc-chat.md",
            mime="text/markdown",
            use_container_width=False,
        )

        if st.session_state.get("last_agent_meta"):
            meta = st.session_state["last_agent_meta"]
            st.caption(
                f"Routing note: {meta.get('reason', 'No reason available.')}"
            )

        if st.session_state.get("last_sources"):
            with st.expander("View retrieved source chunks", expanded=False):
                for source in st.session_state["last_sources"]:
                    score = source.get("score")
                    score_text = f"{score:.4f}" if isinstance(score, float) else "MMR selection"
                    st.markdown(
                        f"**{source['id']}** | File: `{source['source']}` | "
                        f"Page: `{source['page']}` | Score: `{score_text}` | "
                        f"Semantic: `{source['similarity']:.3f}`"
                    )
                    st.info(source["content"])

    with analysis_tab:
        chosen_action = render_analysis_actions()
        if chosen_action:
            with st.spinner(f"Running {chosen_action.lower()}..."):
                st.session_state.analysis_outputs[chosen_action] = run_document_analysis(
                    model,
                    chosen_action,
                    processed["analysis_context"],
                )

        if st.session_state.analysis_outputs:
            st.caption("Analyses below use sampled workspace context and are not exhaustive.")
            for label, output in st.session_state.analysis_outputs.items():
                with st.expander(label, expanded=True):
                    st.markdown(output)
        else:
            st.write("Run a quick analysis to generate a brief, action map, entity map, or study guide.")

    with explorer_tab:
        source_names = sorted(processed["page_texts"].keys())
        if source_names:
            left_col, right_col = st.columns([1, 1.1])

            with left_col:
                selected_source = st.selectbox("Browse source file", source_names)
                pages = sorted(processed["page_texts"][selected_source].keys())
                selected_page = st.selectbox("Page", pages)
                st.text_area(
                    "Extracted text",
                    processed["page_texts"][selected_source][selected_page],
                    height=360,
                )

            with right_col:
                keyword = st.text_input("Search keyword across selected metadata scope")
                if keyword:
                    matches = search_document_chunks(
                        processed["chunks"],
                        keyword,
                        allowed_sources if selected_sources else set(),
                        allowed_input_types if selected_input_types else set(),
                        allowed_pages if not page_error else None,
                    )
                    if matches:
                        for match in matches:
                            st.markdown(
                                f"**{match['source']}** | Page `{match['page']}`"
                            )
                            st.info(match["snippet"])
                    else:
                        st.info("No matching snippets found in the selected metadata scope.")
                else:
                    st.write("Search by keyword to jump directly to relevant snippets.")
        else:
            st.info("No page text is available to browse yet.")

    with evaluation_tab:
        st.markdown("### Accuracy + Quality Evaluation")
        st.write(
            "Add one test case per line as `question || expected_answer` and run baseline vs agent comparison."
        )
        raw_cases = st.text_area(
            "Evaluation cases",
            value=st.session_state.get("evaluation_input", ""),
            height=180,
            placeholder=(
                "What is the contract start date? || The contract starts on 12 March 2026.\n"
                "Who owns the deliverable? || The client owns the final deliverable."
            ),
        )

        col1, col2 = st.columns([1, 1])
        with col1:
            run_eval = st.button("Run evaluation suite", use_container_width=True)
        with col2:
            load_demo = st.button("Load Demo Cases", use_container_width=True)
            
        if load_demo:
            demo_cases = (
                "What dependencies are listed in requirements.txt? || Google Generative AI, LangChain, Streamlit, FAISS, and others.\\n"
                "What chunking strategies are supported? || It supports Recursive and Semantic chunking.\\n"
                "Is caching enabled for the FAISS index? || Yes, vectors are generated and indexed directly when files are processed.\\n"
                "Which LLM model powers the text generation? || Gemini 2.5 Flash is used for routing, synthesis, and evaluation.\\n"
                "How does the confidence score work? || It factors in semantic similarity, MMR distances, citation inclusion, and document scope coverage."
            )
            st.session_state.evaluation_input = demo_cases
            st.rerun()

        if run_eval:
            st.session_state.evaluation_input = raw_cases
            cases = parse_evaluation_cases(raw_cases)
            if not cases:
                st.warning("No valid evaluation cases found. Use `question || expected_answer` format.")
            else:
                with st.spinner("Running baseline and agent comparisons..."):
                    st.session_state.evaluation_results = run_evaluation_suite(
                        model,
                        processed["vectorstore"],
                        cases,
                        controls["top_k"],
                        controls["answer_style"],
                        controls["retrieval_mode"],
                        allowed_sources if selected_sources else set(),
                        allowed_input_types if selected_input_types else set(),
                        allowed_pages if not page_error else None,
                    )

        eval_results = st.session_state.get("evaluation_results")
        if eval_results and eval_results.get("rows"):
            summary = eval_results["summary"]
            metric_cols = st.columns(4)
            metric_cols[0].metric("Baseline Accuracy", f"{summary['baseline_accuracy']:.2f}%")
            metric_cols[1].metric("Agent Accuracy", f"{summary['agent_accuracy']:.2f}%")
            metric_cols[2].metric("Baseline Quality", f"{summary['baseline_quality']:.2f}%")
            metric_cols[3].metric("Agent Quality", f"{summary['agent_quality']:.2f}%")

            delta_cols = st.columns(2)
            delta_cols[0].metric("Accuracy Delta", f"{summary['accuracy_delta']:+.2f}%")
            delta_cols[1].metric("Quality Delta", f"{summary['quality_delta']:+.2f}%")

            eval_df = pd.DataFrame(eval_results["rows"])
            st.markdown("#### Performance Breakdown")
            st.dataframe(eval_df, use_container_width=True)

            st.markdown("#### Baseline vs. Agent Visual Dashboard")
            chart_df = eval_df.melt(
                id_vars=["Question"], 
                value_vars=["Baseline Quality", "Agent Quality", "Baseline Accuracy", "Agent Accuracy"], 
                var_name="Metric", 
                value_name="Score"
            )
            
            bars = alt.Chart(chart_df).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                x=alt.X('Metric:N', title=None, axis=alt.Axis(labels=False, ticks=False)),
                y=alt.Y('Score:Q', title='Score (%)', scale=alt.Scale(domain=[0, 100])),
                color=alt.Color('Metric:N', scale=alt.Scale(scheme='tableau10')),
                tooltip=['Question', 'Metric', 'Score'],
                column=alt.Column('Question:N', header=alt.Header(labelOrient='bottom', titleOrient='top', labelAngle=-45, labelFontSize=10))
            ).properties(
                width=130,
                height=320
            ).configure_view(
                stroke=None
            )
            st.altair_chart(bars, use_container_width=False)
        else:
            st.write("Run the evaluation suite to compare baseline and agentic response quality.")

    render_footer()


if __name__ == "__main__":
    main()
