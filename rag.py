import os
import time
import chromadb
from google import genai
from google.genai import types
from dotenv import load_dotenv

# Load API Key
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# 1. Configuration (The "Pro" Setup)
EMBEDDING_MODEL = "models/gemini-embedding-001"
GENERATION_MODEL = "models/gemini-2.5-flash"

# 2. Initialize simple In-Memory Database
chroma_client = chromadb.Client()
collection = chroma_client.create_collection(name="knowledge_base")

# 3. Index the Knowledge Base
print(f"Initializing RAG with {GENERATION_MODEL}...")
with open("knowledge.txt", "r") as f:
    chunks = [line.strip() for line in f.readlines() if line.strip()]

for i, chunk in enumerate(chunks):
    # Small pause to stay within free tier limits during startup
    time.sleep(1)
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=chunk,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT")
    )
    collection.add(
        ids=[str(i)],
        embeddings=[response.embeddings[0].values],
        documents=[chunk]
    )


print("Ask anything about Quantum-Ball or type 'exit' to quit.")

# 4. The Chat Loop
while True:
    query = input("\nYou: ")
    if query.lower() in ["exit", "quit"]:
        break

    try:
        # Step A: Retrieve context
        query_response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=query,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
        )
        query_embedding = query_response.embeddings[0].values
        
        results = collection.query(query_embeddings=[query_embedding], n_results=1)
        context = results['documents'][0][0]

        # Step B: Generate answer using the retrieved context
        response = client.models.generate_content(
            model=GENERATION_MODEL,
            contents=f"Context: {context}\n\nQuestion: {query}\n\nAnswer the question based only on the context above."
        )
        
        print(f"Chatbot: {response.text}")

    except Exception as e:
        print(f"Error: {e}")
