
import os
import uuid
import shutil
from typing import List
import streamlit as st
from dotenv import load_dotenv

import google.generativeai as genai
from langchain_community.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import PyPDFLoader
from langchain.schema import Document

# ------------------- CONFIGURATION -------------------
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")

if not API_KEY:
    st.error("❌ Missing GOOGLE_API_KEY in .env file")
    st.stop()

genai.configure(api_key=API_KEY)
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


# directory for storing all loaded documents
UPLOAD_DIR = "./uploaded_docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)


# ------------------- PIPELINE FUNCTIONS -------------------
#loading documents
def load_documents(file_paths: List[str]) -> List[Document]:
    docs = []
    for path in file_paths:
        try:
            loader = PyPDFLoader(path)
            docs.extend(loader.load())
        except Exception as e:
            st.warning(f"⚠️ Could not load {path}: {e}")
    return docs

## spliiting the text and creating vector db for storing embeddings
def split_and_embed(documents: List[Document]):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_documents(documents)
    return FAISS.from_documents(chunks, embedding_model)

# retrieve relevant context
def retrieve_context(vectordb: FAISS, query: str, k: int = 5) -> str:
    retriever = vectordb.as_retriever(search_kwargs={"k": k})
    relevant_docs = retriever.get_relevant_documents(query)
    return "\n\n".join([doc.page_content for doc in relevant_docs])


# get the gemini response
def gemini_answer(prompt: str) -> str:
    try:
        model = genai.GenerativeModel("gemini-1.5-flash")
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"❌ LLM Error: {e}"


# ------------------- STREAMLIT APP -------------------
st.set_page_config(page_title="📄 PDF Chatbot with Memory", page_icon="📄", layout="wide")
st.title("📄 PDF RAG Chatbot with Conversation Memory")

# Session state for chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "vectordb" not in st.session_state:
    st.session_state.vectordb = None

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
        docs = load_documents(saved_files)
        st.session_state.vectordb = split_and_embed(docs)
    st.success("✅ Documents processed and ready!")


query = st.text_input("💬 Your question:")

if st.button("🔍 Ask"):
    if not st.session_state.vectordb:
        st.error("Please upload and process PDFs first.")
    elif not query.strip():
        st.error("Please enter a question.")
    else:
        with st.spinner("Thinking..."):
            # Retrieve relevant context from PDFs
            context = retrieve_context(st.session_state.vectordb, query)

            # Build prompt with chat history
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

            # Save to chat history
            st.session_state.chat_history.append((query, answer))

        st.subheader("💡 Answer")
        st.write(answer)

# Display chat history
if st.session_state.chat_history:
    st.subheader("🗨 Chat History")
    for i, (q, a) in enumerate(st.session_state.chat_history, 1):
        st.markdown(f"**Q{i}:** {q}")
        st.markdown(f"**A{i}:** {a}")

# Reset conversation
if st.button("♻️ Start New Chat"):
    st.session_state.chat_history = []
    st.success("Chat history cleared!")
