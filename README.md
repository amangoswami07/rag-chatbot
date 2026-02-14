# RAG Chatbot: Quantum-Ball AI

This is a **Retrieval-Augmented Generation (RAG)** chatbot built from scratch using Python. It demonstrates how to combine a Large Language Model (Google Gemini) with a custom knowledge base (a text file) to answer questions about specific, private data.

This code was finally refined using LLM to ensure optimal performance and structure.

## Features
- **Custom Knowledge Base:** Uses a local text file (`knowledge.txt`) as the source of truth.
- **Vector Search:** Uses `ChromaDB` to store and retrieve text embeddings.
- **LLM Integration:** Connects to Google's Gemini API for generating answers.
- **Context Awareness:** The AI only answers based on the provided context, reducing hallucinations.

## Setup

1. **Clone the repository**:
   ```bash
   cd rag-chatbot
   ```

2. **Create a Virtual Environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up Environment Variables:**
   - Create a `.env` file in the root directory.
   - Add your Google Gemini API key:
     ```text
     GEMINI_API_KEY=your_api_key_here
     ```

## Usage
Run the chatbot:
```bash
python rag.py
```

## Tech Stack
- **Python 3**
- **Google GenAI SDK** (Gemini 2.5 Pro)
- **ChromaDB** (Vector Database)
