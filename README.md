# Advanced PDF Chatbot

An AI-powered document assistant built with Streamlit, Gemini, LangChain, and FAISS. Upload a PDF or document image, generate a quick overview, ask follow-up questions, and inspect the exact chunks used to answer each query.

## Features

- Grounded RAG workflow for document-based answers
- Cached PDF indexing so repeated interactions stay fast
- Chat-style interface with session memory
- Document summary generation with suggested follow-up questions
- Source chunk viewer with page references and similarity scores
- Document insights panel showing pages, chunks, and word counts
- Resettable conversation state for cleaner exploration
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

1. Upload a PDF or document image in the Streamlit app.
2. PDFs are parsed directly, while images are converted to PDF and transcribed with Gemini.
3. The extracted text is split into chunks.
4. Chunks are embedded and stored in a FAISS vector index.
5. Your question retrieves the most relevant chunks.
6. Gemini answers using only the retrieved document context.
7. The app shows the supporting source chunks for transparency.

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
