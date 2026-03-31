import streamlit as st
import os
from dotenv import load_dotenv
import google.generativeai as genai

# 1. LOAD ENV (Explicit path check)
load_dotenv() 

# 2. GEMINI CONFIG + ERROR HANDLING
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    st.error("🔑 API Key not found! Please check your .env file or Environment Variables.")
    st.stop()

try:
    genai.configure(api_key=api_key)
    # Testing the key immediately with a lightweight call
    model = genai.GenerativeModel("gemini-2.5-flash") # Use 1.5-flash for maximum stability during testing
    model.generate_content("connection test")
except Exception as e:
    st.error(f"❌ API Key Error: {e}")
    st.info("Make sure you got your key from https://aistudio.google.com/")
    st.stop()

# 3. LANGCHAIN IMPORTS
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# 4. UI SETUP
st.set_page_config(page_title="PDF Chatbot", layout="wide")
st.title("📄 PDF Chatbot (Gemini + RAG)")

# Sidebar for debug/info
with st.sidebar:
    st.header("Settings")
    if st.button("Clear Cache/Temp"):
        if os.path.exists("temp.pdf"):
            os.remove("temp.pdf")
        st.rerun()

uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

if uploaded_file:
    # Save temp file safely
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.getbuffer())

    # 5. RAG PIPELINE
    with st.status("Processing PDF...", expanded=True) as status:
        st.write("Reading document...")
        loader = PyPDFLoader("temp.pdf")
        documents = loader.load()

        st.write("Splitting text into chunks...")
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        docs = splitter.split_documents(documents)
        
        if len(docs) == 0:
            st.error("❌ No readable text found in PDF.")
            st.stop()

        st.write(f"Generating embeddings for {len(docs)} chunks...")
        embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"}
        )

        st.write("Building Vector Database...")
        db = FAISS.from_documents(docs, embeddings)
        retriever = db.as_retriever(search_kwargs={"k": 3}) # Retrieve top 3 chunks
        status.update(label="System Ready!", state="complete", expanded=False)

    # 6. CHAT INTERFACE
    query = st.text_input("💬 Ask a question about your PDF:")

    if query:
        with st.spinner("Gemini is thinking..."):
            relevant_docs = retriever.invoke(query)
            context = "\n\n".join([doc.page_content for doc in relevant_docs])

            prompt = f"""
            Answer the question based ONLY on the context provided. 
            If the answer isn't in the context, say 'I cannot find the answer in the uploaded document.'
            
            Context: {context}
            Question: {query}
            """

            try:
                response = model.generate_content(prompt)
                st.subheader("🤖 Answer")
                st.markdown(response.text)
                
                # Source display
                with st.expander("📚 View Source Chunks"):
                    for i, doc in enumerate(relevant_docs):
                        st.markdown(f"**Chunk {i+1} (Page {doc.metadata.get('page', 'N/A')}):**")
                        st.info(doc.page_content)
            except Exception as e:
                st.error(f"Generation Error: {e}")