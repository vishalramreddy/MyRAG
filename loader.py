from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

def load_and_chunk_pdf(pdf_path):
    # load the pdf
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    print(f"Total pages loaded: {len(pages)}")

    # split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 500,
        chunk_overlap = 50
    )

    chunks = splitter.split_documents(pages)

    print(f"Total chunks created: {len(chunks)}")
    print(f"Sample chunk: {chunks[0].page_content}")

    return chunks

