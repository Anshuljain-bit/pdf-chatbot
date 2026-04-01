import hashlib
import math
import os
import tempfile
from collections import defaultdict
from io import BytesIO
from typing import Dict, List, Optional, Set, Tuple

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

st.set_page_config(page_title="Advanced PDF Chatbot v2", layout="wide")

SUGGESTED_PROMPTS = [
    "Give me the executive summary of this document.",
    "List the most important facts with page references.",
    "What deadlines, dates, or action items are mentioned?",
    "Quiz me on the document so I can study it.",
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
3. Two likely follow-up questions a reader should ask next
If something is not visible in the provided context, say so.
""",
    "Action items": """
List action items, responsibilities, commitments, dates, deadlines, and next steps.
Use bullets and include page references when possible.
If no action items are visible, say that clearly.
""",
    "Key entities": """
Identify important people, teams, companies, products, or concepts mentioned in the context.
For each one, give a short explanation of why it matters.
Use page references when possible.
""",
    "Study guide": """
Create a compact study guide with:
1. Core ideas
2. Important definitions or terms
3. Five practice questions with short answers
Use only the provided context.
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
            font-size: 2.65rem;
            line-height: 1.02;
            font-weight: 700;
            color: #142230;
            margin: 0 0 0.5rem 0;
        }

        .hero-copy {
            color: var(--muted);
            font-size: 1rem;
            line-height: 1.72;
            max-width: 780px;
            margin: 0;
        }

        .insight-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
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
            font-size: 1.35rem;
            color: #15283b;
            font-weight: 700;
            line-height: 1.2;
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
            <div class="hero-kicker">Document Workspace v2</div>
            <h1 class="hero-title">Upgraded AI Chat for PDFs and Scanned Documents</h1>
            <p class="hero-copy">
                Upload a PDF or image, ask grounded questions, inspect cited passages, run one-click analyses,
                browse extracted page text, export your conversation, and turn the assistant into a cleaner
                research or study workspace.
            </p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_welcome_panel() -> None:
    st.markdown(
        """
        <div class="panel-card">
            <h3>Start With a File</h3>
            <p>
                Upload a PDF, screenshot, or scanned image to build a searchable document workspace.
                The app can summarize content, answer questions with citations, surface action items,
                browse extracted page text, and read answers aloud.
            </p>
            <p>
                Supported formats: PDF, PNG, JPG, JPEG, and WEBP.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_workspace_cards(stats: Dict, file_name: str, top_k: int, retrieval_mode: str) -> None:
    st.markdown(
        f"""
        <div class="insight-grid">
            <div class="insight-card">
                <div class="insight-label">Current File</div>
                <div class="insight-value">{file_name}</div>
            </div>
            <div class="insight-card">
                <div class="insight-label">Pages</div>
                <div class="insight-value">{stats["pages"]}</div>
            </div>
            <div class="insight-card">
                <div class="insight-label">Retrieval</div>
                <div class="insight-value">{retrieval_mode} / {top_k} chunks</div>
            </div>
            <div class="insight-card">
                <div class="insight-label">Read Time</div>
                <div class="insight-value">{stats["reading_minutes"]} min</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    st.caption(
        "Built for grounded answers: inspect the cited chunks, browse extracted text, and reset the workspace anytime."
    )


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


def build_document_key(file_bytes: bytes, chunk_size: int, chunk_overlap: int) -> str:
    return f"{compute_file_hash(file_bytes)}:{chunk_size}:{chunk_overlap}"


def extract_page_number(doc: Document) -> int:
    page_number = doc.metadata.get("page", 0)
    if isinstance(page_number, int):
        return page_number + 1
    return 1


def clean_text(text: str) -> str:
    return " ".join(text.split())


def clip_text(text: str, limit: int) -> str:
    cleaned = clean_text(text)
    if len(cleaned) <= limit:
        return cleaned
    return f"{cleaned[: limit - 3].rstrip()}..."


def build_analysis_context(chunks: List[Document], max_chars: int = 22000) -> str:
    if not chunks:
        return ""

    sample_count = min(12, len(chunks))
    step = max(1, math.ceil(len(chunks) / sample_count))
    selected_indices = list(range(0, len(chunks), step))
    if selected_indices[-1] != len(chunks) - 1:
        selected_indices.append(len(chunks) - 1)

    parts: List[str] = []
    total_chars = 0
    for index in selected_indices:
        chunk = chunks[index]
        cleaned = clip_text(chunk.page_content, 1400)
        if not cleaned:
            continue
        block = f"[Page {extract_page_number(chunk)}] {cleaned}"
        projected = total_chars + len(block) + 2
        if projected > max_chars and parts:
            break
        parts.append(block)
        total_chars = projected

    return "\n\n".join(parts)


def build_document_brief(chunks: List[Document]) -> str:
    return build_analysis_context(chunks, max_chars=7000)


def build_page_text_map(documents: List[Document]) -> Dict[int, str]:
    pages: Dict[int, List[str]] = defaultdict(list)
    for doc in documents:
        text = clean_text(doc.page_content)
        if text:
            pages[extract_page_number(doc)].append(text)
    return {page: "\n\n".join(parts) for page, parts in sorted(pages.items())}


def assemble_processed_document(
    documents: List[Document],
    file_name: str,
    chunk_size: int,
    chunk_overlap: int,
) -> Dict:
    readable_documents = [doc for doc in documents if clean_text(doc.page_content)]
    if not readable_documents:
        raise DocumentProcessingError(
            "Text could not be extracted from this file. Try another file or run OCR first."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(readable_documents)
    if not chunks:
        raise DocumentProcessingError("No readable text found in the uploaded file.")

    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)

    full_text = " ".join(doc.page_content for doc in readable_documents)
    words = full_text.split()
    page_numbers = {extract_page_number(doc) for doc in readable_documents}
    average_chunk_words = math.ceil(
        sum(len(doc.page_content.split()) for doc in chunks) / max(len(chunks), 1)
    )

    return {
        "file_name": file_name,
        "documents": readable_documents,
        "chunks": chunks,
        "vectorstore": vectorstore,
        "page_texts": build_page_text_map(readable_documents),
        "analysis_context": build_analysis_context(chunks),
        "stats": {
            "pages": max(page_numbers) if page_numbers else len(readable_documents),
            "chunks": len(chunks),
            "words": len(words),
            "avg_chunk_words": average_chunk_words,
            "reading_minutes": max(1, math.ceil(len(words) / 220)),
            "preview": build_document_brief(chunks),
        },
    }


def summarize_document(model: genai.GenerativeModel, analysis_context: str) -> str:
    prompt = f"""
You are summarizing an uploaded document for a user.
Use only the document context below.

Create:
1. A 3-4 sentence summary
2. Four concise bullet highlights
3. Three useful follow-up questions the user can ask next

If the context appears partial, say "Based on the visible document context" rather than implying full coverage.

Document context:
{analysis_context}
"""
    try:
        response = model.generate_content(prompt)
    except Exception as exc:
        return format_model_error(exc)
    return response.text.strip()


def run_document_analysis(
    model: genai.GenerativeModel,
    analysis_name: str,
    analysis_context: str,
) -> str:
    prompt = f"""
You are analyzing an uploaded document.
Use only the supplied document context.
Do not invent missing facts.
If something is not visible, say "not visible in the provided context."
Include page references like (p. 3) when possible.

Task:
{ANALYSIS_PROMPTS[analysis_name]}

Document context:
{analysis_context}
"""
    try:
        response = model.generate_content(prompt)
    except Exception as exc:
        return format_model_error(exc)
    return response.text.strip()


def convert_image_to_pdf_bytes(file_bytes: bytes) -> bytes:
    with Image.open(BytesIO(file_bytes)) as image:
        rgb_image = image.convert("RGB")
        pdf_buffer = BytesIO()
        rgb_image.save(pdf_buffer, format="PDF")
    return pdf_buffer.getvalue()


@st.cache_resource(show_spinner=False)
def process_image(
    file_bytes: bytes,
    file_name: str,
    mime_type: str,
    chunk_size: int,
    chunk_overlap: int,
) -> Dict:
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
            "No readable text could be extracted from this image. Try a clearer image."
        )

    documents = [
        Document(
            page_content=extracted_text,
            metadata={
                "page": 0,
                "source": file_name,
                "input_type": "image",
                "mime_type": mime_type,
            },
        )
    ]
    return assemble_processed_document(documents, file_name, chunk_size, chunk_overlap)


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

    readable_documents = [doc for doc in documents if clean_text(doc.page_content)]
    if not readable_documents:
        raise DocumentProcessingError(
            "This PDF does not contain selectable text. It is likely a scanned or image-only PDF."
        )

    return assemble_processed_document(readable_documents, file_name, chunk_size, chunk_overlap)


def initialize_workspace_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("last_sources", [])
    st.session_state.setdefault("document_summary", "")
    st.session_state.setdefault("analysis_outputs", {})
    st.session_state.setdefault("last_spoken_answer", "")


def reset_chat_state(document_key: str) -> None:
    initialize_workspace_state()
    if st.session_state.get("active_document_key") != document_key:
        st.session_state.active_document_key = document_key
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "The document workspace is ready. Ask a question, run a quick analysis, "
                    "or inspect the extracted source text."
                ),
            }
        ]
        st.session_state.last_sources = []
        st.session_state.document_summary = ""
        st.session_state.analysis_outputs = {}
        st.session_state.last_spoken_answer = ""


def clear_workspace_state() -> None:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Workspace reset complete. Ask a fresh question about the current file.",
        }
    ]
    st.session_state.last_sources = []
    st.session_state.document_summary = ""
    st.session_state.analysis_outputs = {}
    st.session_state.last_spoken_answer = ""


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

    invalid_pages = [page for page in selected_pages if page < 1 or page > max_pages]
    if invalid_pages:
        return None, f"Pages must stay within `1-{max_pages}`."

    return selected_pages, None


def format_sources(results: List[Tuple[Document, Optional[float]]]) -> List[Dict]:
    formatted = []
    for doc, score in results:
        formatted.append(
            {
                "page": extract_page_number(doc),
                "score": None if score is None else float(score),
                "content": clean_text(doc.page_content),
            }
        )
    return formatted


def retrieve_relevant_chunks(
    vectorstore: FAISS,
    question: str,
    top_k: int,
    retrieval_mode: str,
    allowed_pages: Optional[Set[int]],
) -> List[Tuple[Document, Optional[float]]]:
    fetch_k = max(12, top_k * 4)
    if retrieval_mode == "Diverse":
        docs = vectorstore.max_marginal_relevance_search(question, k=fetch_k, fetch_k=fetch_k)
        results: List[Tuple[Document, Optional[float]]] = [(doc, None) for doc in docs]
    else:
        raw_results = vectorstore.similarity_search_with_score(question, k=fetch_k)
        results = [(doc, score) for doc, score in raw_results]

    if allowed_pages is not None:
        results = [result for result in results if extract_page_number(result[0]) in allowed_pages]

    return results[:top_k]


def answer_question(
    model: genai.GenerativeModel,
    vectorstore: FAISS,
    question: str,
    chat_history: List[Dict[str, str]],
    top_k: int,
    answer_style: str,
    retrieval_mode: str,
    allowed_pages: Optional[Set[int]],
) -> Tuple[str, List[Dict]]:
    results = retrieve_relevant_chunks(vectorstore, question, top_k, retrieval_mode, allowed_pages)
    source_payload = format_sources(results)

    if not source_payload:
        scope = "the selected pages" if allowed_pages else "the document"
        return (
            f"I couldn't find enough supporting passages in {scope} to answer that confidently. "
            "Try widening the page filter, switching retrieval mode, or rephrasing the question.",
            [],
        )

    context_blocks = [f"[Page {source['page']}] {source['content']}" for source in source_payload]
    recent_history = "\n".join(
        f"{item['role'].title()}: {item['content']}" for item in chat_history[-6:]
    )
    page_scope = (
        f"Limit yourself to information supported by pages {sorted(allowed_pages)}."
        if allowed_pages
        else "Use any retrieved page that supports the answer."
    )

    prompt = f"""
You are a careful document-grounded assistant.
Answer using only the retrieved document context.
If the answer is missing, uncertain, or only partially supported, say that clearly.
Always cite page numbers like (p. 4) when possible.
Do not invent definitions, dates, or names.

Answer style:
{ANSWER_STYLES[answer_style]}

Instruction about page scope:
{page_scope}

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


def search_document_chunks(chunks: List[Document], keyword: str, limit: int = 8) -> List[Dict]:
    needle = keyword.strip().lower()
    if not needle:
        return []

    matches = []
    for chunk in chunks:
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
                "page": extract_page_number(chunk),
                "snippet": snippet,
            }
        )
        if len(matches) >= limit:
            break

    return matches


def render_suggested_prompts() -> Optional[str]:
    st.markdown("**Suggested prompts**")
    columns = st.columns(len(SUGGESTED_PROMPTS))
    selected_prompt = None
    for index, prompt in enumerate(SUGGESTED_PROMPTS):
        if columns[index].button(prompt, use_container_width=True):
            selected_prompt = prompt
    return selected_prompt


def render_analysis_actions() -> Optional[str]:
    st.markdown("**Quick analysis tools**")
    buttons = list(ANALYSIS_PROMPTS.keys())
    columns = st.columns(len(buttons))
    chosen_action = None
    for index, label in enumerate(buttons):
        if columns[index].button(label, use_container_width=True):
            chosen_action = label
    return chosen_action


def render_sidebar() -> Tuple[Dict, object]:
    with st.sidebar:
        st.header("Workspace Controls")
        chunk_size = st.slider("Chunk size", min_value=700, max_value=1800, value=1200, step=100)
        chunk_overlap = st.slider("Chunk overlap", min_value=50, max_value=400, value=200, step=25)
        top_k = st.slider("Retrieved chunks", min_value=2, max_value=10, value=4)
        retrieval_mode = st.selectbox("Retrieval mode", ["Focused", "Diverse"])
        answer_style = st.selectbox("Answer style", list(ANSWER_STYLES.keys()))
        page_filter = st.text_input("Limit to pages", placeholder="Example: 1-3, 8")
        generate_summary = st.button("Generate quick overview", use_container_width=True)
        voice_mode = st.checkbox("Read answers aloud", value=False)
        reset_chat = st.button("Reset workspace", use_container_width=True)
        st.divider()
        metrics_container = st.container()

    return (
        {
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "top_k": top_k,
            "retrieval_mode": retrieval_mode,
            "answer_style": answer_style,
            "page_filter": page_filter,
            "generate_summary": generate_summary,
            "voice_mode": voice_mode,
            "reset_chat": reset_chat,
        },
        metrics_container,
    )


def export_chat_markdown(file_name: str, messages: List[Dict[str, str]]) -> str:
    lines = [f"# Chat Transcript for {file_name}", ""]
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


def main() -> None:
    apply_custom_theme()
    render_hero()

    controls, sidebar_metrics = render_sidebar()
    model = configure_model()
    uploaded_file = st.file_uploader(
        "Upload a PDF or image",
        type=["pdf", "png", "jpg", "jpeg", "webp"],
    )

    if not uploaded_file:
        render_welcome_panel()
        render_footer()
        return

    file_bytes = uploaded_file.getvalue()
    document_key = build_document_key(
        file_bytes,
        controls["chunk_size"],
        controls["chunk_overlap"],
    )
    reset_chat_state(document_key)

    with st.status("Processing document...", expanded=True) as status:
        st.write("Reading the file and building the vector index")
        try:
            extension = os.path.splitext(uploaded_file.name)[1].lower()
            if extension == ".pdf":
                processed = process_pdf(
                    file_bytes,
                    uploaded_file.name,
                    controls["chunk_size"],
                    controls["chunk_overlap"],
                )
            else:
                st.write("Running OCR on the uploaded image")
                processed = process_image(
                    file_bytes,
                    uploaded_file.name,
                    uploaded_file.type or "image/png",
                    controls["chunk_size"],
                    controls["chunk_overlap"],
                )
        except DocumentProcessingError as exc:
            status.update(label="Could not read document text", state="error", expanded=True)
            st.error(str(exc))
            st.info(
                "Tip: text PDFs work best. For images, use a clear scan with readable text. "
                "For scanned PDFs, convert pages to images or run OCR first."
            )
            st.stop()
        except Exception as exc:
            status.update(label="Document processing failed", state="error", expanded=True)
            st.error(f"Unexpected document processing error: {exc}")
            st.stop()
        status.update(label="Document ready", state="complete", expanded=False)

    with sidebar_metrics:
        st.subheader("Document insights")
        st.metric("Pages", processed["stats"]["pages"])
        st.metric("Chunks", processed["stats"]["chunks"])
        st.metric("Words", processed["stats"]["words"])
        st.metric("Avg chunk words", processed["stats"]["avg_chunk_words"])
        st.metric("Read time", f"{processed['stats']['reading_minutes']} min")

    if controls["reset_chat"]:
        clear_workspace_state()
        st.rerun()

    allowed_pages, page_error = parse_page_filter(
        controls["page_filter"],
        processed["stats"]["pages"],
    )
    if page_error:
        st.sidebar.warning(page_error)

    render_workspace_cards(
        processed["stats"],
        processed["file_name"],
        controls["top_k"],
        controls["retrieval_mode"],
    )

    top_col, side_col = st.columns([2.1, 1])
    with top_col:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.subheader("Quick Overview")
        if controls["generate_summary"] and not st.session_state.get("document_summary"):
            with st.spinner("Generating overview..."):
                st.session_state.document_summary = summarize_document(
                    model,
                    processed["analysis_context"],
                )

        if st.session_state.get("document_summary"):
            st.markdown(st.session_state.document_summary)
        else:
            st.write("Use the sidebar to generate a high-level overview and follow-up questions.")
        st.markdown("</div>", unsafe_allow_html=True)

    with side_col:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.subheader("Workspace Snapshot")
        st.write(f"File: `{processed['file_name']}`")
        st.write(f"Pages detected: `{processed['stats']['pages']}`")
        st.write(f"Indexed chunks: `{processed['stats']['chunks']}`")
        st.write(f"Answer style: `{controls['answer_style']}`")
        st.write(f"Voice mode: `{'On' if controls['voice_mode'] else 'Off'}`")
        if allowed_pages:
            st.write(f"Page scope: `{', '.join(str(page) for page in sorted(allowed_pages))}`")
        else:
            st.write("Page scope: `All pages`")
        st.markdown("</div>", unsafe_allow_html=True)

    chat_tab, analysis_tab, explorer_tab = st.tabs(["Chat", "Analysis Lab", "Explorer"])

    with chat_tab:
        selected_prompt = render_suggested_prompts()

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        user_question = st.chat_input("Ask something about this file")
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
                        controls["top_k"],
                        controls["answer_style"],
                        controls["retrieval_mode"],
                        allowed_pages if not page_error else None,
                    )
                    st.markdown(answer)

            st.session_state.messages.append({"role": "assistant", "content": answer})
            st.session_state.last_sources = sources

            if controls["voice_mode"] and st.session_state.get("last_spoken_answer") != answer:
                speak_answer(answer)
                st.session_state.last_spoken_answer = answer

        transcript = export_chat_markdown(processed["file_name"], st.session_state.messages)
        st.download_button(
            "Download chat transcript",
            data=transcript,
            file_name=f"{os.path.splitext(processed['file_name'])[0]}-chat.md",
            mime="text/markdown",
            use_container_width=False,
        )

        if st.session_state.get("last_sources"):
            with st.expander("View retrieved source chunks", expanded=False):
                for index, source in enumerate(st.session_state["last_sources"], start=1):
                    score_text = (
                        f"{source['score']:.4f}" if source["score"] is not None else "MMR selection"
                    )
                    st.markdown(
                        f"**Source {index}** | Page: `{source['page']}` | Retrieval score: `{score_text}`"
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
            st.caption("These quick analyses are generated from a representative sample of the document context.")
            for label, output in st.session_state.analysis_outputs.items():
                with st.expander(label, expanded=True):
                    st.markdown(output)
        else:
            st.write("Run a quick analysis to generate a brief, action item list, entity map, or study guide.")

    with explorer_tab:
        page_numbers = sorted(processed["page_texts"].keys())
        if page_numbers:
            left_col, right_col = st.columns([1, 1.1])
            with left_col:
                selected_page = st.selectbox("Browse extracted page text", page_numbers)
                st.text_area(
                    "Extracted text",
                    processed["page_texts"][selected_page],
                    height=360,
                )

            with right_col:
                keyword = st.text_input("Search for a keyword or phrase across the document")
                if keyword:
                    matches = search_document_chunks(processed["chunks"], keyword)
                    if matches:
                        for match in matches:
                            st.markdown(f"**Page {match['page']}**")
                            st.info(match["snippet"])
                    else:
                        st.info("No matching snippets were found in the extracted text.")
                else:
                    st.write("Search by keyword to jump straight to relevant snippets.")
        else:
            st.info("No page text is available to browse for this file.")

    render_footer()


if __name__ == "__main__":
    main()
