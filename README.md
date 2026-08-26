# 📄 RAG AI PDF Chatbot

An intelligent Retrieval-Augmented Generation (RAG) chatbot system that lets users upload PDF documents and ask questions grounded directly in the document's content.

## 🚀 Features

- **Streamlit Interactive UI (`app.py`):** 100% free local execution using open-source models (`TinyLlama-1.1B-Chat` + HuggingFace Embeddings).
- **CLI Assistant (`api.py`):** Terminal-based chatbot powered by OpenAI's `gpt-4o-mini` and `FAISS` vector search.
- **Fast Vector Retrieval:** Chunks and indexes document text using `RecursiveCharacterTextSplitter` and `FAISS`.

## 🛠️ Project Structure

```text
chatbot/
├── app.py              # Streamlit Web Application (Local Open-Source LLM)
├── api.py              # Command Line Interface (OpenAI API)
├── requirements.txt    # Project dependencies
├── .gitignore          # Excluded system/environment files
└── README.md           # Project documentation
