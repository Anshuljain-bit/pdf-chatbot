# pdf-chatbot
# 📄 PDF Chatbot using RAG (Retrieval-Augmented Generation)  An intelligent AI-powered chatbot that allows users to upload PDF documents and ask questions based on their content. The system uses Retrieval-Augmented Generation (RAG) to provide accurate, context-aware answers.  ## 🚀 Features - 📂 Upload and analyze PDF documents - 🔍 Semantic search using vector embeddings - 🤖 AI-powered question answering (Google Gemini) - 📊 Context-based responses (no hallucination) - 📚 Source chunk visibility for transparency - ⚡ Fast retrieval using FAISS vector database  ## 🧠 Tech Stack - Python - Streamlit (UI) - LangChain - FAISS (Vector Database) - Google Gemini API - HuggingFace Embeddings  ## ⚙️ How It Works 1. PDF is uploaded and parsed 2. Text is split into chunks 3. Chunks are converted into embeddings 4. Stored in FAISS vector database 5. User query → semantic search retrieves relevant chunks 6. Gemini generates answer based on retrieved context  ## 🎯 Use Cases - 📚 Study assistant (CA Law, Notes, Books) - 📄 Document analysis - 💼 Business knowledge base chatbot - ⚖️ Legal document assistant  ## 🔐 Setup 1. Clone the repository 2. Create `.env` file:
# 📄 PDF Chatbot using RAG (Retrieval-Augmented Generation)

An intelligent AI-powered chatbot that allows users to upload PDF documents and ask questions based on their content. The system uses Retrieval-Augmented Generation (RAG) to provide accurate, context-aware answers.

## 🚀 Features
- 📂 Upload and analyze PDF documents
- 🔍 Semantic search using vector embeddings
- 🤖 AI-powered question answering (Google Gemini)
- 📊 Context-based responses (no hallucination)
- 📚 Source chunk visibility for transparency
- ⚡ Fast retrieval using FAISS vector database

## 🧠 Tech Stack
- Python
- Streamlit (UI)
- LangChain
- FAISS (Vector Database)
- Google Gemini API
- HuggingFace Embeddings

## ⚙️ How It Works
1. PDF is uploaded and parsed
2. Text is split into chunks
3. Chunks are converted into embeddings
4. Stored in FAISS vector database
5. User query → semantic search retrieves relevant chunks
6. Gemini generates answer based on retrieved context

## 🎯 Use Cases
- 📚 Study assistant (CA Law, Notes, Books)
- 📄 Document analysis
- 💼 Business knowledge base chatbot
- ⚖️ Legal document assistant

## 🔐 Setup
1. Clone the repository
2. Create `.env` file: