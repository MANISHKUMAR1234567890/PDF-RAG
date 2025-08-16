import os
import shutil
import uuid
import streamlit as st
from typing import List
import google.generativeai as genai
from langchain_community.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import PyPDFLoader
from langchain.schema import Document

# ------------------- SETUP -------------------
os.environ["GOOGLE_API_KEY"] = "*********"  # Replace with your API key
genai.configure(api_key=os.environ["GOOGLE_API_KEY"])


#embedding model for generating embedding of the text
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


#directory to store all the document that used by the bot
UPLOAD_DIR = "./uploaded_docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# ------------------- UTILITIES -------------------

#document loading 
def load_documents(file_paths: List[str]) -> List[Document]:
    docs = []
    for path in file_paths:
        if path.endswith(".pdf"):
            loader = PyPDFLoader(path)
            docs.extend(loader.load())
    return docs

# splitting text and creating vector DB
def build_vector_db(documents: List[Document]):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_documents(documents)
    return FAISS.from_documents(chunks, embedding_model)

#function for generating response

def gemini_generate(prompt: str) -> str:
    model = genai.GenerativeModel("gemini-1.5-flash")
    response = model.generate_content(prompt)
    return response.text

# ------------------- STREAMLIT APP -------------------
st.set_page_config(page_title="PDF RAG with semantic search", page_icon="📄", layout="wide")
st.title("📄 PDF RAG with semantic search")


#file uploader
uploaded_files = st.file_uploader(
    "Upload one or more PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

query = st.text_input("Enter your question")

if st.button("Get Answer"):
    if not uploaded_files:
        st.error("Please upload at least one PDF file.")
    elif not query.strip():
        st.error("Please enter a question.")
    else:
        # Save uploaded PDFs
        saved_files = []
        for uploaded_file in uploaded_files:
            file_id = str(uuid.uuid4())
            file_path = os.path.join(UPLOAD_DIR, f"{file_id}_{uploaded_file.name}")
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(uploaded_file, buffer)
            saved_files.append(file_path)

        try:
            with st.spinner("Processing documents..."):
                # Load & index
                documents = load_documents(saved_files)
                vectordb = build_vector_db(documents)
                retriever = vectordb.as_retriever(search_kwargs={"k": 5})

                # Retrieve relevant docs
                relevant_docs = retriever.get_relevant_documents(query)
                context = "\n\n".join([doc.page_content for doc in relevant_docs])

                # Send to Gemini
                prompt = f"""Answer the question using only the following context.
If the answer is not in the context, say "Not enough information."

Question:
{query}

Context:
{context}
"""
                answer = gemini_generate(prompt)

            st.subheader("Answer")
            st.write(answer)

            

        except Exception as e:
            st.error(f"Error: {e}")
