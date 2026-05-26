import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings # used for embeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone

def store_in_pinecone(chunks):
    # connect to pinecone 
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

    # Delete existing vectors only if present
    index = pc.Index("doc-qa")
    stats = index.describe_index_stats()
    if stats['total_vector_count'] > 0:
        index.delete(delete_all=True)
        print("Cleared existing vectors!...")

    else:
        print("Index is empty!...")

    # intialize Gemini embeddings
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001"
    )

    # Convert the chunks to vector embeddings and load to pinecone db
    vectorstore = PineconeVectorStore.from_documents(
        documents = chunks,
        embedding = embeddings,
        index_name="doc-qa"

    )

    print("Successfully stored in Pinecone!...",vectorstore)

    return vectorstore
