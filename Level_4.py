
import os
import uuid
import shutil
from typing import List, Dict
import streamlit as st
from dotenv import load_dotenv

import google.generativeai as genai
from langchain_community.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import PyPDFLoader
from langchain.schema import Document

# ------------------- CONFIG -------------------
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    st.error("❌ Missing GOOGLE_API_KEY in .env file")
    st.stop()

genai.configure(api_key=API_KEY)
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

UPLOAD_DIR = "./uploaded_docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)


# ------------------- PIPELINE -------------------
# loading documents and extracting meta data
def load_documents_with_metadata(file_paths: List[str]) -> List[Document]:
    """
    Load PDFs and attach metadata: file name, page number, section title (if extractable).
    """
    docs = []
    for path in file_paths:
        try:
            loader = PyPDFLoader(path)
            raw_docs = loader.load()
            for doc in raw_docs:
                doc.metadata["source"] = os.path.basename(path)
                # Ensure page numbers are stored
                if "page" not in doc.metadata:
                    doc.metadata["page"] = doc.metadata.get("page_number", "Unknown")
                # Try to detect a section title 
                first_line = doc.page_content.strip().split("\n")[0]
                if len(first_line) < 80:
                    doc.metadata["section_title"] = first_line
                else:
                    doc.metadata["section_title"] = "N/A"
                docs.append(doc)
        except Exception as e:
            st.warning(f"⚠️ Could not load {path}: {e}")
    return docs

# spliiting the text and creating vector db for storing embeddings
def split_and_embed_with_metadata(documents: List[Document]) -> FAISS:
    """
    Split documents into chunks while preserving metadata.
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_documents(documents)
    return FAISS.from_documents(chunks, embedding_model)

# retrieve relevant context
def retrieve_context_with_filter(vectordb: FAISS, query: str, k: int = 5, doc_filter: str = None) -> List[Document]:
    """
    Retrieve chunks, optionally filtering by document name.
    """
    if doc_filter:
        retriever = vectordb.as_retriever(search_kwargs={"k": k, "filter": {"source": doc_filter}})
    else:
        retriever = vectordb.as_retriever(search_kwargs={"k": k})
    return retriever.get_relevant_documents(query)

#get response
def gemini_answer(prompt: str) -> str:
    try:
        model = genai.GenerativeModel("gemini-1.5-flash")
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"❌ LLM Error: {e}"


# ------------------- STREAMLIT APP -------------------
st.set_page_config(page_title="📄 PDF Chatbot with Metadata & Memory", page_icon="📄", layout="wide")
st.title("📄 PDF RAG Chatbot with Metadata, Filtering & Memory")

# Session state for memory
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "vectordb" not in st.session_state:
    st.session_state.vectordb = None
if "all_docs" not in st.session_state:
    st.session_state.all_docs = []

uploaded_files = st.file_uploader("📂 Upload PDFs", type=["pdf"], accept_multiple_files=True)

if uploaded_files and st.button("📑 Process PDFs"):
    saved_files = []
    for uploaded_file in uploaded_files:
        file_id = str(uuid.uuid4())
        file_path = os.path.join(UPLOAD_DIR, f"{file_id}_{uploaded_file.name}")
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(uploaded_file, buffer)
        saved_files.append(file_path)

    with st.spinner("Processing documents..."):
        docs = load_documents_with_metadata(saved_files)
        st.session_state.vectordb = split_and_embed_with_metadata(docs)
        st.session_state.all_docs = list(set([doc.metadata["source"] for doc in docs]))
    st.success("✅ Documents processed and ready!")


# Document filter UI
doc_filter = None
if st.session_state.all_docs:
    doc_filter = st.selectbox("🔍 Filter search by document (optional):", ["All"] + st.session_state.all_docs)
    if doc_filter == "All":
        doc_filter = None

query = st.text_input("💬 Your question:")

if st.button("🔍 Ask"):
    if not st.session_state.vectordb:
        st.error("Please upload and process PDFs first.")
    elif not query.strip():
        st.error("Please enter a question.")
    else:
        with st.spinner("Thinking..."):
            # Retrieve relevant docs
            retrieved_docs = retrieve_context_with_filter(st.session_state.vectordb, query, k=2, doc_filter=doc_filter)
            context = "\n\n".join([doc.page_content for doc in retrieved_docs])

            # Build prompt with memory
            history_text = "\n".join([f"User: {q}\nAssistant: {a}" for q, a in st.session_state.chat_history])
            prompt = f"""
You are a helpful assistant. Use ONLY the context from the PDFs plus conversation history to answer.
If you don't know, say "Not enough information."

Conversation so far:
{history_text}

User question:
{query}

PDF Context:
{context}
"""
            answer = gemini_answer(prompt)

            # Save to memory
            st.session_state.chat_history.append((query, answer))

        st.subheader("💡 Answer")
        st.write(answer)

        # Show retrieved sources
        st.markdown("**📚 Sources used:**")
        for doc in retrieved_docs:
            st.markdown(f"- **{doc.metadata.get('source', 'Unknown')}** | Page: {doc.metadata.get('page', '?')} | Section: {doc.metadata.get('section_title', 'N/A')}")

# Show history
if st.session_state.chat_history:
    st.subheader("🗨 Chat History")
    for i, (q, a) in enumerate(st.session_state.chat_history, 1):
        st.markdown(f"**Q{i}:** {q}")
        st.markdown(f"**A{i}:** {a}")

# Reset chat
if st.button("♻️ Start New Chat"):
    st.session_state.chat_history = []
    st.success("Chat history cleared!")
