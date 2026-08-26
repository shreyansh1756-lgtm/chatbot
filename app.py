import streamlit as st
from transformers import pipeline
import os

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from pypdf import PdfReader
from transformers import pipeline

chatbot = pipeline(
    "text-generation",
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
)

# 🤖 Free chatbot model

# 🧬 Free embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

st.set_page_config(page_title="PDF Chatbot", layout="wide")
st.title("📄 AI PDF Chatbot")

# 📄 PDF loader
def load_pdf(file_path):
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

# 📤 Upload PDF
uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    text = load_pdf("temp.pdf")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    docs = text_splitter.create_documents([text])

    db = FAISS.from_documents(docs, embeddings)
    retriever = db.as_retriever()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    user_input = st.chat_input("Ask something about the PDF...")

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})

        # 🔍 Get context from PDF
        docs = retriever.get_relevant_documents(user_input)
        context = "\n".join([doc.page_content for doc in docs[:3]])

        # 🧠 Combine context + question
        prompt = f"{context}\n\nQuestion: {user_input}"

        # 🤖 Generate response
        prompt = f"""
[INST]
Use the following context to answer the question.

Context:
{context}

Question:
{user_input}
[/INST]
"""

result = chatbot(
    prompt,
    max_new_tokens=200,
    do_sample=True,
    temperature=0.7
)

bot_reply = result[0]['generated_text']
bot_reply = result[0]['generated_text']

st.session_state.messages.append({"role": "assistant", "content": bot_reply})

    # 💬 Display chat
for msg in st.session_state.messages:
        st.chat_message(msg["role"]).write(msg["content"])