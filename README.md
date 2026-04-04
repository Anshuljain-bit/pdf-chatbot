# Advanced PDF Chatbot

An AI-powered document assistant built with Streamlit, Gemini, LangChain, and FAISS. Upload a PDF or document image, generate a quick overview, ask follow-up questions, and inspect the exact chunks used to answer each query.

## Features

- Advanced RAG controls with `Recursive` or `Semantic` chunking
- Top-k retrieval plus retrieval mode (`Similarity` and `Diverse (MMR)`)
- Metadata filtering by source file, input type, and page range
- Multi-document indexing and cross-document querying in one workspace
- Agent layer that routes each prompt to `search`, `summarize`, or `answer`
- Hallucination-reduction flow with mandatory citations, confidence score, and explicit `I don't know` fallback
- Source chunk viewer with source IDs (`S1`, `S2`), page references, and retrieval signals
- Evaluation tab for baseline vs agentic comparison on custom test cases
- Image upload support for `png`, `jpg`, `jpeg`, and `webp`
- Automatic image-to-PDF conversion plus Gemini-based text extraction

## Tech Stack

- Python
- Streamlit
- Google Gemini
- LangChain
- FAISS
- HuggingFace Embeddings

## How It Works

1. Upload one or more PDFs and/or document images.
2. PDFs are parsed directly, while images are OCR-transcribed with Gemini.
3. Text is chunked using recursive or semantic chunking.
4. Chunks are embedded and stored in a shared FAISS index across all uploaded files.
5. The agent decides whether to search, summarize, or answer.
6. Retrieval applies metadata filters and top-k selection before generation.
7. Responses include citations, confidence scoring, and strict `I don't know` handling when support is weak.
8. Evaluation cases (`question || expected_answer`) can be run to compare baseline vs agentic quality.

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_api_key_here
```

4. Run the app:

```bash
streamlit run app.py
```

## Suggested Use Cases

- Study assistant for notes, books, scanned notes, and course material
- Contract and policy review
- Internal knowledge base exploration
- Research paper Q&A
- Fast PDF summarization
- Image document chat for screenshots and scanned pages
