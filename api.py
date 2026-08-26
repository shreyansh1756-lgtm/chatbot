import os
from openai import OpenAI
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

pdf_path = "your_file.pdf"
if not os.path.exists(pdf_path):
    raise FileNotFoundError(f"Place your PDF as '{pdf_path}' in the root directory before running.")

# Load and Split PDF
loader = PyPDFLoader(pdf_path)
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = text_splitter.split_documents(documents)

# Vector Store
embeddings = OpenAIEmbeddings(openai_api_key=os.getenv("OPENAI_API_KEY"))
db = FAISS.from_documents(docs, embeddings)
retriever = db.as_retriever()

# Memory system
system_instruction = {"role": "system", "content": "You are a helpful assistant answering strictly from the provided PDF context."}
conversation_history = []

print("Chatbot initialized! Type 'exit' to quit.\n")

while True:
    user_input = input("You: ").strip()
    if user_input.lower() == "exit":
        break
    if not user_input:
        continue

    # Retrieve context
    docs = retriever.invoke(user_input)
    context = "\n".join([doc.page_content for doc in docs[:3]])

    # Inject context into current prompt without polluting history
    turn_prompt = f"Context:\n{context}\n\nQuestion:\n{user_input}"
    
    api_messages = [system_instruction] + conversation_history + [{"role": "user", "content": turn_prompt}]

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=api_messages
    )

    bot_reply = response.choices[0].message.content
    print(f"\nBot: {bot_reply}\n")

    # Store standard clean Q&A in memory history
    conversation_history.append({"role": "user", "content": user_input})
    conversation_history.append({"role": "assistant", "content": bot_reply})

    # Memory Window Management (Keep last 10 exchanges)
    if len(conversation_history) > 20:
        conversation_history = conversation_history[-20:]