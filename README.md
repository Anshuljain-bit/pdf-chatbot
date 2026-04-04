# Advanced PDF Chatbot

Advanced PDF Chatbot is an agentic document intelligence app built with Streamlit, Gemini 2.5 Flash, LangChain, and FAISS. It helps users upload PDFs or document images, ask grounded questions, inspect supporting evidence, and compare baseline versus agentic responses in one workspace.

## Project Summary

This project turns PDFs and scanned document images into a searchable, source-aware chat experience. It combines multi-file ingestion, configurable chunking, retrieval controls, and intelligent routing so answers stay useful, explainable, and tied to the uploaded content.

## Project Description

The application uses a Retrieval-Augmented Generation (RAG) pipeline with recursive or semantic chunking, FAISS-based vector search, metadata-aware filtering, and agent routing across `search`, `summarize`, and `answer` actions. It also includes confidence scoring, citation-first responses, Gemini-powered OCR for images, and an evaluation suite with demo cases and visual performance comparisons.

## About the Project

The app is designed as a practical document assistant for students, researchers, analysts, and teams who need fast summaries, reliable Q&A, and transparent retrieval evidence. The focus is on grounded answers, clear source visibility, and measurable quality improvements over a baseline workflow.

## Features

- Upload PDFs and document images in one workspace
- OCR document images with Gemini before indexing
- Use `Recursive` or `Semantic` chunking strategies
- Tune retrieval with `Similarity` or `Diverse (MMR)` modes
- Filter results by source file, input type, and page range
- Route prompts through `search`, `summarize`, or `answer` agent actions
- Return citation-backed answers with confidence scoring and explicit fallback behavior
- Inspect retrieved chunks with source IDs, page references, and retrieval signals
- Run evaluation cases and load demo examples for faster benchmarking
- Compare baseline and agentic results with a visual dashboard

## Tech Stack

- Python
- Streamlit
- Google Gemini 2.5 Flash
- LangChain
- FAISS
- HuggingFace Embeddings
- Altair

## How It Works

1. Upload one or more PDFs and/or document images.
2. PDFs are parsed directly, while images are converted and transcribed with Gemini.
3. Text is chunked using the selected strategy and embedded into a shared FAISS index.
4. The app retrieves relevant chunks using search settings and metadata filters.
5. The agent decides whether the query should be handled as `search`, `summarize`, or `answer`.
6. Responses are generated with citations, confidence scoring, and strict fallback behavior when evidence is weak.
7. Evaluation cases can be run to compare baseline and agentic performance side by side.

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create your local environment file from the example and add your API key:

```bash
copy .env.example .env
```

```env
GOOGLE_API_KEY=your_google_api_key_here
```

4. Run the app:

```bash
venv\Scripts\python -m streamlit run app.py
```

## Suggested Use Cases

- Study assistant for notes, books, and course material
- Contract, policy, and report review
- Internal knowledge base exploration
- Research paper Q&A and summarization
- Document comparison and evidence lookup
- Image document chat for screenshots and scanned pages
