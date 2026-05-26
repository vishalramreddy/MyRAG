# 📄 Document Q&A - RAG Application

A web application that lets you upload any PDF and ask questions about it using AI. Built using RAG (Retrieval-Augmented Generation) architecture.

## 🎯 What it does
- Upload any PDF document
- Ask questions in natural language
- Get accurate answers powered by Google Gemini AI

## 🛠️ Tech Stack
- **LangChain** — AI pipeline orchestration
- **Google Gemini API** — Embeddings and Q&A
- **Pinecone** — Vector database
- **Streamlit** — Web UI
- **Python 3.11**

## 🧠 Architecture
PDF → Chunks → Gemini Embeddings → Pinecone
↓
Answer ← Gemini ← Relevant Chunks ← Question
## ⚙️ How to run locally

### 1. Clone the repo
```bash
git clone https://github.com/vishalramreddy/MyRAG.git
cd document-qa

2. Create conda environment
Bash
conda create -n docqa python=3.11
conda activate docqa

3. Install dependencies
Bash
pip install -r requirements.txt

4. Set up API keys
Create a .env file:
Code
GOOGLE_API_KEY=your-gemini-key-here
PINECONE_API_KEY=your-pinecone-key-here

5. Run the app
Bash
streamlit run app.py

🔑 Get API Keys
Google Gemini: aistudio.google.com
Pinecone: app.pinecone.io
