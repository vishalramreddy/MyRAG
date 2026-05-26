import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore

def get_retriever():
    # Initailize the Gemini Embedder
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001"
    )

    # connect to exixting Pinecone index
    vectorstore = PineconeVectorStore(
        index_name="doc-qa",
        embedding=embeddings
    )

    # convert vectorstore to retriever
    retriever = vectorstore.as_retriever(
        search_kwargs = {"k":3}
    )

    return retriever