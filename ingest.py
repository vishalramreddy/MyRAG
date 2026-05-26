from dotenv import load_dotenv
from loader import load_and_chunk_pdf
from embedder import store_in_pinecone

load_dotenv()

def ingest(pdf_path):
    print("starting ingestion...")

    # calling loader function and convert to chunks
    chunks = load_and_chunk_pdf(pdf_path)
    
    # storing the chunks into vector store 
    vectorstore = store_in_pinecone(chunks)

    print("Ingestion complete...")

    return vectorstore

ingest("sample.pdf")
