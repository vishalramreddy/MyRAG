import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from retriever import get_retriever

load_dotenv()

def build_qa_chain():
    # Initialize Gemini 
    llm = ChatGoogleGenerativeAI(
        model = "gemini-3.5-flash",
        temperature = 0.3
    )

    # custom prompt
    prompt = PromptTemplate.from_template(
        """
        You are a helpful assistant that answers questions based on the provided context.
        Use only the context below to answer the question.
        If you don't know the answer, just say "I don't have enough information."

        context: {context}
        question: {question}

        Anwer: 
           
        """
    )

    # helper function to format the retrievd information from vextorstore
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    
    # Build the chain using pipe operator
    chain = (
        {"context": get_retriever() | format_docs,
         "question": RunnablePassthrough()}
         | prompt
         | llm
         | StrOutputParser()
    ) 

    return chain

# test it
if __name__ == "__main__":
    chain = build_qa_chain()
    question = "What are the key highlights of the budget?"
    answer = chain.invoke(question)
    print(f"\n Question: {question}")
    print(f"Answer: {answer}")