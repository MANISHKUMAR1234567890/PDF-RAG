import os
import re
import tempfile
import streamlit as st
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

# LLM / embeddings / vectorstore
import google.generativeai as genai
from langchain_core.documents import Document as LCDocument
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# load env
load_dotenv()

# check GEMINI key
GEMINI_KEY = os.getenv("GOOGLE_API_KEY")
if not GEMINI_KEY:
    st.error("❌ Missing GEMINI_API_KEY in .env file (set GEMINI_API_KEY=...)")
    st.stop()

st.set_page_config(page_title="RAG System with Gemini AI", layout="wide", page_icon="🤖")


# -------------------------
# Tool abstractions
# -------------------------
class Tool:
    """Simple tool interface"""
    def name(self) -> str:
        raise NotImplementedError

    def description(self) -> str:
        raise NotImplementedError

    def execute(self, query: str, context: List[LCDocument]) -> str:
        raise NotImplementedError


class SummaryTool(Tool):
    def __init__(self, gemini_client):
        self.model = gemini_client

    def name(self) -> str:
        return "summarizer"

    def description(self) -> str:
        return "Summarizes the retrieved documents using Gemini AI"

    def execute(self, query: str, context: List[LCDocument]) -> str:
        if not context:
            return "No documents found to summarize."

        combined_text = "\n\n".join([doc.page_content for doc in context[:6]])
        prompt = f"""
You are an expert document summarizer. Provide a concise but comprehensive summary.

User Query: {query}

Document Content:
{combined_text}

Return:
1) Short summary
2) Key details relevant to the query (bullet points)
3) Notable insights / conclusions
"""
        try:
            resp_text = call_gemini(self.model, prompt)
            return f"📋 **Document Summary**\n\n{resp_text}"
        except Exception as e:
            return f"❌ Error generating summary: {str(e)}"


class QATool(Tool):
    def __init__(self, gemini_client):
        self.model = gemini_client

    def name(self) -> str:
        return "qa"

    def description(self) -> str:
        return "Answers specific questions based on the retrieved document context"

    def execute(self, query: str, context: List[LCDocument]) -> str:
        if not context:
            return "No relevant documents found."

        context_text = "\n\n".join([
            f"[Doc {i+1} | metadata={doc.metadata}]\n{doc.page_content}"
            for i, doc in enumerate(context[:4])
        ])
        prompt = f"""
You are an expert assistant. Use ONLY the provided context to answer the question.

Context:
{context_text}

Question: {query}

Instructions:
1) Answer directly and comprehensively
2) If context is insufficient, say so
3) When possible, cite which document (by index) supports your answer
"""
        try:
            resp_text = call_gemini(self.model, prompt)
            return f"💬 **Answer:**\n\n{resp_text}"
        except Exception as e:
            return f"❌ Error generating answer: {str(e)}"


# -------------------------
# Helper: robust Gemini call
# -------------------------
def call_gemini(model_client, prompt: str) -> str:
    """
    Robust Gemini call using the latest google.generativeai API.
    """
    try:
        response = model_client.generate_content(prompt)
        return response.text if hasattr(response, "text") else str(response)
    except Exception as e:
        raise RuntimeError(f"Failed to call Gemini: {e}")


class GeminiWrapper:
    def __init__(self, model_name="gemini-1.5-flash"):
        self._model_name = model_name
        self._model = genai.GenerativeModel(model_name)

    def generate_content(self, prompt: str):
        # Direct call to new SDK method
        resp = self._model.generate_content(prompt)
        # Wrap in an object with `.text` for compatibility
        class R:
            pass
        r = R()
        r.text = resp.text if hasattr(resp, "text") else str(resp)
        r.raw = resp
        return r

# -------------------------
# RAG Agent
# -------------------------
class RAGAgent:
    def __init__(self, embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.embedding_model_name = embedding_model_name
        self.vectorstore: Optional[FAISS] = None
        self.model = None  # gemini client
        self.tools: Dict[str, Tool] = {}

    def initialize_gemini(self) -> bool:
        try:
            genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
            self.model = GeminiWrapper("gemini-1.5-flash")
            self.tools = {
                "qa": QATool(self.model),
                "summarizer": SummaryTool(self.model)
            }
            return True
        except Exception as e:
            st.error(f"Error initializing Gemini: {e}")
            return False


    def load_and_process_pdf_fileobj(self, uploaded_file, chunk_size: int = 800, chunk_overlap: int = 100):
        """
        Accept a Streamlit uploaded_file (file-like), write to temp file and process via PyPDFLoader.
        """
        try:
            # write uploaded file to a temp file because PyPDFLoader expects a path
            suffix = ".pdf"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            # Use PyPDFLoader to get LangChain Documents
            loader = PyPDFLoader(tmp_path)
            pages: List[LCDocument] = loader.load()

            # basic cleaning
            for p in pages:
                p.page_content = re.sub(r'\s+', ' ', p.page_content.strip())

            # chunk
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                separators=["\n\n", "\n", ". ", "? ", "! "]
            )
            docs = splitter.split_documents(pages)

            # embeddings + FAISS
            embeddings = HuggingFaceEmbeddings(model_name=self.embedding_model_name)
            self.vectorstore = FAISS.from_documents(docs, embeddings)

            # cleanup temp file
            try:
                os.remove(tmp_path)
            except Exception:
                pass

            return len(docs)
        except Exception as e:
            st.error(f"Error processing PDF: {e}")
            return 0

    def retrieve_documents(self, query: str, top_k: int = 3) -> List[LCDocument]:
        if not self.vectorstore:
            return []
        # similarity_search_with_relevance_scores returns (doc, score)
        try:
            results = self.vectorstore.similarity_search_with_relevance_scores(query, k=top_k)
        except Exception:
            # fallback to similarity_search (no scores)
            docs = self.vectorstore.similarity_search(query, k=top_k)
            # cannot attach scores, return docs
            return docs

        docs_with_scores = []
        for doc, score in results:
            # store score into metadata for later display
            if doc.metadata is None:
                doc.metadata = {}
            doc.metadata["similarity_score"] = float(score)
            docs_with_scores.append(doc)
        return docs_with_scores

    def execute_tool(self, tool_name: str, query: str, context: List[LCDocument]) -> str:
        tool = self.tools.get(tool_name)
        if not tool:
            return f"Tool '{tool_name}' not found."
        return tool.execute(query, context)

    def process_query(self, query: str, tool_name: str = "qa", top_k: int = 3) -> Dict[str, Any]:
        docs = self.retrieve_documents(query, top_k=top_k)
        response_text = self.execute_tool(tool_name, query, docs)
        sources = []
        for d in docs[:4]:
            sources.append({
                "content": d.page_content[:400] + ("..." if len(d.page_content) > 400 else ""),
                "metadata": d.metadata,
                "similarity": float(d.metadata.get("similarity_score", 0.0))
            })
        return {
            "query": query,
            "tool_used": tool_name,
            "response": response_text,
            "retrieved_docs": len(docs),
            "sources": sources
        }


# -------------------------
# Streamlit App
# -------------------------
def main():
    st.title("🤖 RAG System with Gemini AI (Streamlit)")
    st.markdown("Upload PDF documents, build FAISS vectorstore, and ask questions using Google Gemini.")

    # session state
    if "rag_agent" not in st.session_state:
        st.session_state.rag_agent = RAGAgent()
        st.session_state.docs_count = 0
        st.session_state.gemini_initialized = False
        st.session_state.chat_history = []

    agent: RAGAgent = st.session_state.rag_agent

    # initialize Gemini once
    if not st.session_state.gemini_initialized:
        with st.spinner("Initializing Gemini..."):
            ok = agent.initialize_gemini()
            st.session_state.gemini_initialized = ok
            if ok:
                st.success("✅ Gemini initialized")

    with st.sidebar:
        st.header("📄 Document Processing")
        uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])
        chunk_size = st.number_input("Chunk size (words)", min_value=200, max_value=2000, value=800, step=100)
        chunk_overlap = st.number_input("Chunk overlap (words)", min_value=0, max_value=500, value=100, step=50)

        if uploaded_file:
            if st.button("🔄 Process uploaded PDF"):
                with st.spinner("Processing PDF..."):
                    count = agent.load_and_process_pdf_fileobj(uploaded_file, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
                    if count:
                        st.session_state.docs_count = count
                        st.success(f"✅ Processed and stored {count} chunks.")
                    else:
                        st.error("❌ Failed to process PDF")

        st.markdown("---")
        st.header("Status")
        st.write("Gemini initialized:", st.session_state.gemini_initialized)
        st.write("Chunks loaded:", st.session_state.docs_count)

    # main interaction area
    if st.session_state.gemini_initialized and st.session_state.docs_count > 0:
        col1, col2 = st.columns([4, 1])
        with col1:
            query = st.text_input("💬 Enter your query:", placeholder="Ask a question or request a summary...")
        with col2:
            tool_option = st.selectbox("🛠 Tool", ["qa", "summarizer"], format_func=lambda x: {"qa": "❓ Q&A", "summarizer": "📋 Summarizer"}[x])

        if st.button("🚀 Process Query"):
            if not query or not query.strip():
                st.warning("Please enter a query.")
            else:
                with st.spinner("Retrieving documents and calling Gemini..."):
                    result = agent.process_query(query.strip(), tool_option, top_k=4)
                    st.session_state.chat_history.append(result)

        if st.session_state.chat_history:
            st.markdown("---")
            st.header("💬 Results")
            # show last 10
            for entry in reversed(st.session_state.chat_history[-10:]):
                with st.expander(f"🔍 {entry['query']}", expanded=True):
                    st.markdown(f"**Tool:** {entry['tool_used'].title()} | **Sources returned:** {entry['retrieved_docs']}")
                    st.markdown("**Response:**")
                    st.markdown(entry["response"])
                    if entry["sources"]:
                        st.markdown("**Top sources:**")
                        for i, s in enumerate(entry["sources"]):
                            st.write(f"Source {i+1} — similarity: {s['similarity']:.4f}")
                            st.code(s["content"])
            if st.button("🗑 Clear history"):
                st.session_state.chat_history = []
    else:
        st.info("📄 Please upload and process a PDF to enable querying.")

if __name__ == "__main__":
    main()
