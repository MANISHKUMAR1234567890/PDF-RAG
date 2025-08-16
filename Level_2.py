
import os
import uuid
import shutil
from typing import List
import streamlit as st
from dotenv import load_dotenv
import google.generativeai as genai
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

# ------------------- CONFIGURATION -------------------
load_dotenv()  # Load environment variables from .env file
API_KEY = os.getenv("GOOGLE_API_KEY")

if not API_KEY:
    st.error("❌ Missing GOOGLE_API_KEY in environment variables. Add it to your .env file.")
    st.stop()

genai.configure(api_key=API_KEY)
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
UPLOAD_DIR = "./uploaded_docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)


# ------------------- PIPELINE FUNCTIONS -------------------
# loading documents
def load_documents(file_paths: List[str]) -> List[Document]:
    """Load PDFs into LangChain Document objects."""
    docs = []
    for path in file_paths:
        try:
            loader = PyPDFLoader(path)
            docs.extend(loader.load())
        except Exception as e:
            st.warning(f"⚠️ Could not load {path}: {e}")
    return docs

# spliiting the text and creating vector db for storing embeddings
def split_and_embed(documents: List[Document]):
    """Split documents into chunks and store in FAISS vector DB."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_documents(documents)
    return FAISS.from_documents(chunks, embedding_model)

# retrieve relevant context
def retrieve_context(vectordb: FAISS, query: str, k: int = 5) -> str:
    """Retrieve top-k relevant chunks for the query."""
    retriever = vectordb.as_retriever(search_kwargs={"k": k})
    relevant_docs = retriever.get_relevant_documents(query)
    return "\n\n".join([doc.page_content for doc in relevant_docs])


# get the gemini response

def gemini_answer(prompt: str) -> str:
    """Generate an answer from Gemini LLM."""
    try:
        model = genai.GenerativeModel("gemini-1.5-flash")
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"❌ LLM Error: {e}"


# ------------------- STREAMLIT UI -------------------
st.set_page_config(page_title="📄 PDF Semantic Search (Gemini + LangChain)", page_icon="📄", layout="wide")
st.title("📄 PDF RAG Chatbot")
st.caption("Upload PDFs, ask questions, and get answers with Gemini 1.5 Flash & LangChain.")

uploaded_files = st.file_uploader("📂 Upload one or more PDF files", type=["pdf"], accept_multiple_files=True)
query = st.text_input("💬 Ask a question about the uploaded PDFs")

if st.button("🔍 Get Answer"):
    if not uploaded_files:
        st.error("Please upload at least one PDF file.")
    elif not query.strip():
        st.error("Please enter a question.")
    else:
        saved_files = []
        for uploaded_file in uploaded_files:
            file_id = str(uuid.uuid4())
            file_path = os.path.join(UPLOAD_DIR, f"{file_id}_{uploaded_file.name}")
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(uploaded_file, buffer)
            saved_files.append(file_path)

        try:
            with st.spinner("📑 Processing documents..."):
                docs = load_documents(saved_files)
                vectordb = split_and_embed(docs)
                context = retrieve_context(vectordb, query)

                prompt = f"""
                You are an AI assistant. Use ONLY the context below to answer.
                If the context does not contain the answer, say "Not enough information."

                Question:
                {query}

                Context:
                {context}
                """
                answer = gemini_answer(prompt)

            st.subheader("💡 Answer")
            st.write(answer)

        except Exception as e:
            st.error(f"Unexpected error: {e}")
