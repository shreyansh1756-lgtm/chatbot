from openai import OpenAI
import os

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

# 🔐 OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# 📄 Load PDF
loader = PyPDFLoader("your_file.pdf")
documents = loader.load()

# ✂️ Split
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
docs = text_splitter.split_documents(documents)

# 🧬 Embeddings + DB
embeddings = OpenAIEmbeddings(openai_api_key=os.getenv("OPENAI_API_KEY"))
db = FAISS.from_documents(docs, embeddings)

retriever = db.as_retriever()

# 💬 Chat memory
messages = [
    {"role": "system", "content": "You are a funny college assistant who answers from the given PDF when possible."}
]

print("Chatbot with PDF started! Type 'exit' to stop.\n")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    # 🔍 Retrieve relevant PDF chunks
    docs = retriever.get_relevant_documents(user_input)
    context = "\n".join([doc.page_content for doc in docs[:3]])

    # 🧠 Combine context + question
    prompt = f"""
Use the following context to answer the question.

Context:
{context}

Question:
{user_input}
"""

    messages.append({"role": "user", "content": prompt})

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages
    )

    bot_reply = response.choices[0].message.content
    messages.append({"role": "assistant", "content": bot_reply})

    print("Bot:", bot_reply)

    # 🧹 memory control
    if len(messages) > 20:
        messages = [messages[0]] + messages[-19:]