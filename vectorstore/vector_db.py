import os
import shutil

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from config import UPLOAD_FOLDER, DB_PATH
from embeddings.embedding import get_embedding


def create_vectorstore(
    embedding_model,
    chunk_size,
    chunk_overlap
):
    """
    Creates a Chroma vector database from
    all PDFs inside the uploads folder.
    """

    # -----------------------------
    # Load all uploaded PDFs
    # -----------------------------

    documents = []

    pdf_files = [
        file for file in os.listdir(UPLOAD_FOLDER)
        if file.lower().endswith(".pdf")
    ]

    if len(pdf_files) == 0:
        raise Exception("No PDF files found.")

    for pdf in pdf_files:

        pdf_path = os.path.join(
            UPLOAD_FOLDER,
            pdf
        )

        loader = PyPDFLoader(pdf_path)

        docs = loader.load()

        # Save source PDF name
        for doc in docs:
            doc.metadata["source"] = pdf

        documents.extend(docs)

    # -----------------------------
    # Chunking
    # -----------------------------

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    chunks = splitter.split_documents(documents)

    # -----------------------------
    # Embeddings
    # -----------------------------

    embedding = get_embedding(
        embedding_model
    )

    # -----------------------------
    # Delete old DB
    # -----------------------------

    if os.path.exists(DB_PATH):
        shutil.rmtree(DB_PATH)

    # -----------------------------
    # Create Chroma
    # -----------------------------

    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embedding,
        persist_directory=DB_PATH
    )

    return vectordb


def load_vectorstore(
    embedding_model
):
    """
    Loads an existing Chroma vector DB.
    """

    embedding = get_embedding(
        embedding_model
    )

    vectordb = Chroma(
        persist_directory=DB_PATH,
        embedding_function=embedding
    )

    return vectordb