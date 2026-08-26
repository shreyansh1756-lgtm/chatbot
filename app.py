import os
import tempfile
import streamlit as st
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from transformers import pipeline

# Configure Page
st.set_page_config(page_title="PDF Chatbot", layout="wide")
st.title("📄 AI PDF Chatbot")

# Load Models (Cached to prevent reloading on re-renders)
@st.cache_resource
def load_llm():
    return pipeline(
        "text-generation",
        model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        max_new_tokens=200,
        do_sample=True,
        temperature=0.7
    )

@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

chatbot = load_llm()
embeddings = load_embeddings()

def load_pdf_text(file_bytes):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(file_bytes)
        tmp_path = tmp_file.name
    
    reader = PdfReader(tmp_path)
    text = "".join([page.extract_text() or "" for page in reader.pages])
    os.remove(tmp_path)
    return text

# Upload PDF
uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file:
    # Process PDF and initialize vectorstore once per upload
    if "vectorstore" not in st.session_state or st.session_state.get("current_file") != uploaded_file.name:
        with st.spinner("Processing PDF content..."):
            raw_text = load_pdf_text(uploaded_file.read())
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
            docs = text_splitter.create_documents([raw_text])
            
            st.session_state.vectorstore = FAISS.from_documents(docs, embeddings)
            st.session_state.current_file = uploaded_file.name
            st.session_state.messages = []

    retriever = st.session_state.vectorstore.as_retriever()

    # Render previous messages
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        st.chat_message(msg["role"]).write(msg["content"])

    # User Input Handling
    if user_input := st.chat_input("Ask something about the PDF..."):
        st.session_state.messages.append({"role": "user", "content": user_input})
        st.chat_message("user").write(user_input)

        # Retrieve relevant context
        docs = retriever.invoke(user_input)
        context = "\n".join([doc.page_content for doc in docs[:3]])

        # Construct prompt template
        prompt = f"""<|system|>
Use the following context to answer the question concisely. If the context does not contain the answer, state that you don't know.
Context:
{context}</s>
<|user|>
{user_input}</s>
<|assistant|>
"""

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = chatbot(prompt)
                full_text = result[0]["generated_text"]
                
                # Extract assistant output only (strip prompt prefix)
                if "<|assistant|>" in full_text:
                    bot_reply = full_text.split("<|assistant|>")[-1].strip()
                else:
                    bot_reply = full_text[len(prompt):].strip()

                st.write(bot_reply)

        st.session_state.messages.append({"role": "assistant", "content": bot_reply})