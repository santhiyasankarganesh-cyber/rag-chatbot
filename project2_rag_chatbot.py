


import os
import streamlit as st
from dotenv import load_dotenv



load_dotenv("/Users/mahalakshmi/Desktop/.env")

print("DEBUG KEY:", os.getenv("GROQ_API_KEY"))
from langchain_groq import ChatGroq
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.schema import Document

# ── Load environment variables ───────────────────────────────
load_dotenv()
GROQ_API_KEY = "your_groq_key_here"

# ── Streamlit Page Config ────────────────────────────────────
st.set_page_config(
    page_title="AI Document Chatbot",
    page_icon="🤖",
    layout="wide"
)

# ── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1A56A0, #0D3472);
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        margin-bottom: 20px;
    }
    .main-header h1 { color: white; font-size: 2rem; margin: 0; }
    .main-header p  { color: #B8D4F0; margin: 5px 0 0 0; }

    .chat-user {
        background: #E8F0FE;
        border-left: 4px solid #1A56A0;
        padding: 12px 16px;
        border-radius: 8px;
        margin: 8px 0;
    }
    .chat-bot {
        background: #F0FFF4;
        border-left: 4px solid #28A745;
        padding: 12px 16px;
        border-radius: 8px;
        margin: 8px 0;
    }
    .source-box {
        background: #FFF8E1;
        border: 1px solid #FFD54F;
        padding: 8px 12px;
        border-radius: 6px;
        font-size: 0.85rem;
        color: #555;
        margin-top: 6px;
    }
    .stButton > button {
        background: #1A56A0;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 8px 20px;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ───────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🤖 AI Document Q&A Chatbot</h1>
    <p>Upload a PDF or paste text — ask anything about it using LLaMA 3</p>
</div>
""", unsafe_allow_html=True)

# ── Session State Init ───────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "chain" not in st.session_state:
    st.session_state.chain = None

# ── Helper: Build RAG Pipeline ───────────────────────────────
@st.cache_resource(show_spinner=False)
def build_pipeline(documents_hash):
    """Build the retrieval chain — cached so it only rebuilds when docs change."""

    # 1. Embeddings model (free, runs locally)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )

    # 2. Vector store (FAISS — fast similarity search)
    vectorstore = FAISS.from_documents(
        st.session_state.documents,
        embeddings
    )

    # 3. LLM — LLaMA 3 via Groq (free & fast)
    llm = ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model_name="llama3-8b-8192",
        temperature=0.3,
        max_tokens=1024
    )

    # 4. Memory — remembers conversation history
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer"
    )

    # 5. RAG Chain — combines retrieval + LLM
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}  # Retrieve top 4 relevant chunks
        ),
        memory=memory,
        return_source_documents=True,
        verbose=False
    )

    return vectorstore, chain

# ── Sidebar: Document Upload ─────────────────────────────────
with st.sidebar:
    st.header("📁 Upload Your Document")

    input_method = st.radio("Choose input method:", ["Upload PDF", "Paste Text"])

    if input_method == "Upload PDF":
        uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])
        if uploaded_file:
            # Save temporarily and load
            tmp_path = f"/tmp/{uploaded_file.name}"
            with open(tmp_path, "wb") as f:
                f.write(uploaded_file.getvalue())

            with st.spinner("📖 Reading PDF..."):
                loader = PyPDFLoader(tmp_path)
                raw_docs = loader.load()
            st.success(f"✅ Loaded {len(raw_docs)} pages")

    else:
        pasted_text = st.text_area(
            "Paste your text here:",
            height=200,
            placeholder="Paste any article, notes, or document text here..."
        )
        if pasted_text:
            raw_docs = [Document(page_content=pasted_text, metadata={"source": "pasted_text"})]

    # ── Process Button ──────────────────────────────────────
    if st.button("⚡ Process & Build Index", use_container_width=True):
        if 'raw_docs' in locals() and raw_docs:
            with st.spinner("🔨 Chunking & indexing..."):
                # Split into chunks
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=500,       # Each chunk = 500 characters
                    chunk_overlap=50,     # 50 char overlap prevents context loss
                    separators=["\n\n", "\n", ".", " "]
                )
                st.session_state.documents = splitter.split_documents(raw_docs)

                # Build pipeline
                doc_hash = str(len(st.session_state.documents))
                vs, chain = build_pipeline(doc_hash)
                st.session_state.vectorstore = vs
                st.session_state.chain = chain
                st.session_state.chat_history = []

            st.success(f"✅ Indexed {len(st.session_state.documents)} chunks!")
            st.info("💬 Now ask questions in the chat!")
        else:
            st.warning("Please upload a PDF or paste text first.")

    # ── Info ────────────────────────────────────────────────
    st.divider()
    st.markdown("**How it works:**")
    st.markdown("""
    1. 📄 Document → split into chunks
    2. 🔢 Chunks → vector embeddings
    3. 🗃️ Embeddings stored in FAISS
    4. 💬 Your question → find similar chunks
    5. 🤖 LLaMA 3 answers using those chunks
    """)

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

# ── Main Chat Area ───────────────────────────────────────────
col1, col2 = st.columns([3, 1])

with col1:
    st.subheader("💬 Chat")

    # Display chat history
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(f'<div class="chat-user">👤 <strong>You:</strong> {msg["content"]}</div>',
                        unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="chat-bot">🤖 <strong>AI:</strong> {msg["content"]}</div>',
                        unsafe_allow_html=True)
            if "sources" in msg and msg["sources"]:
                sources_text = " | ".join(set([s.metadata.get("source", "Document") for s in msg["sources"]]))
                st.markdown(f'<div class="source-box">📌 Sources: {sources_text}</div>',
                            unsafe_allow_html=True)

    # Input
    if st.session_state.chain:
        question = st.chat_input("Ask anything about your document...")
        if question:
            st.session_state.chat_history.append({"role": "user", "content": question})

            with st.spinner("🤔 Thinking..."):
                result = st.session_state.chain({"question": question})
                answer = result["answer"]
                sources = result.get("source_documents", [])

            st.session_state.chat_history.append({
                "role": "assistant",
                "content": answer,
                "sources": sources
            })
            st.rerun()
    else:
        st.info("👈 Upload a document and click **Process & Build Index** to start chatting!")

with col2:
    st.subheader("📊 Stats")
    if st.session_state.vectorstore:
        st.metric("Chunks Indexed", len(st.session_state.documents))
        st.metric("Messages", len(st.session_state.chat_history))
        st.success("System Ready")
    else:
        st.warning("No document loaded")

    st.divider()
    st.caption("Built with LangChain + Groq LLaMA 3 + FAISS")
    st.caption("By Santhiya Sankarganesh")


# ══════════════════════════════════════════════════════════════
# STANDALONE TEST (no Streamlit) — run with: python project2_rag_chatbot.py test
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__" and len(os.sys.argv) > 1 and os.sys.argv[1] == "test":
    print("🧪 Running standalone RAG test...")

    from langchain_groq import ChatGroq
    from langchain_community.vectorstores import FAISS
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain.schema import Document

    # Sample document
    sample_text = """
    Artificial Intelligence (AI) is intelligence demonstrated by machines.
    Machine Learning is a subset of AI that enables systems to learn from data.
    Deep Learning uses neural networks with many layers to learn complex patterns.
    Natural Language Processing (NLP) allows computers to understand human language.
    Large Language Models (LLMs) like GPT and LLaMA are trained on massive text datasets.
    """

    docs = [Document(page_content=sample_text, metadata={"source": "test"})]

    splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    llm = ChatGroq(groq_api_key=GROQ_API_KEY, model_name="llama3-8b-8192", temperature=0.3)
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True, output_key="answer")
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(search_kwargs={"k": 2}),
        memory=memory,
        return_source_documents=True
    )

    questions = ["What is machine learning?", "How does deep learning work?"]
    for q in questions:
        result = chain({"question": q})
        print(f"\n❓ {q}")
        print(f"✅ {result['answer']}")

    print("\n🎉 Project 2 Complete! Run: streamlit run project2_rag_chatbot.py")
