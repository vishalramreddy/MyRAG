import streamlit as st
from dotenv import load_dotenv 
from loader import load_and_chunk_pdf
from embedder import store_in_pinecone
from qa_chain import build_qa_chain
import tempfile
import os

load_dotenv()

# Intialize session state
if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# page config
st.set_page_config(
    page_title="Document Q&A",
)

st.title("Document Q&A")
st.write("Upload a Pdf and ask questions about it...")

# upload pdf
upload_file = st.file_uploader("Upload you pdf.",type="pdf")


if upload_file is not None:
    # save uploaded file temporarly into disk
    with tempfile.NamedTemporaryFile(delete=False,suffix=".pdf") as tmp:
        tmp.write(upload_file.read())
        tmp_path = tmp.name

    if not st.session_state.pdf_processed:

      # process pdf
        with st.spinner("Processing Pdf..."):
           chunks = load_and_chunk_pdf(tmp_path)
           store_in_pinecone(chunks)
           st.session_state.pdf_processed = True
        st.success(f"Pdf Processed successfully and {len(chunks)} chunks stored!...")
    
    # Display Chat history fro the session
    for chat in st.session_state.chat_history:
        with st.chat_message("User: "):
            st.write(chat["Question"])
        with st.chat_message("Halo: "):
            st.write(chat["Answer"])


    # Question input
    Question = st.text_input("Ask a question about you document: ")

    if Question:
        with st.spinner("Thinking..."):
            chain = build_qa_chain()
            answer = chain.invoke(Question)
        st.subheader("Answer: ")
        st.write(answer)

        # Save the chat history to session state
        st.session_state.chat_history.append({
            "Question": Question,
            "Answer": answer # Remember here the answer is declare insode with block but with block has no scope.
        })

    # cleanup temp file from disk
    os.unlink(tmp_path)

