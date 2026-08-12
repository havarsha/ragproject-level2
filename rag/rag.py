import time

from langchain.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

from llms.llm import get_llm
from vectorstore.vector_db import load_vectorstore


def ask_question(
    question,
    embedding_model,
    llm_model,
    top_k
):
    """
    Ask a question from uploaded PDFs.

    Returns:
        answer
        response_time
        retrieved_chunks
        source_pdfs
    """

    # Load vector database
    vectordb = load_vectorstore(embedding_model)

    retriever = vectordb.as_retriever(
        search_kwargs={"k": top_k}
    )

    llm = get_llm(llm_model)

    prompt = ChatPromptTemplate.from_template(
        """
You are a helpful AI assistant.

Answer ONLY from the provided context.

If the answer is not present in the context, reply:

I don't know based on the provided documents.

Context:
{context}

Question:
{input}
"""
    )

    document_chain = create_stuff_documents_chain(
        llm,
        prompt
    )

    retrieval_chain = create_retrieval_chain(
        retriever,
        document_chain
    )

    start = time.perf_counter()

    response = retrieval_chain.invoke(
        {
            "input": question
        }
    )

    end = time.perf_counter()

    response_time = round(end - start, 2)

    retrieved_chunks = []
    source_pdfs = set()

    for doc in response["context"]:
        retrieved_chunks.append(doc.page_content)

        if "source" in doc.metadata:
            source_pdfs.add(doc.metadata["source"])

    return (
        response["answer"],
        response_time,
        retrieved_chunks,
        sorted(list(source_pdfs))
    )