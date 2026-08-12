import os
import shutil
import pandas as pd
import streamlit as st

from config import UPLOAD_FOLDER
from rag.rag import ask_question
from vectorstore.vector_db import create_vectorstore


# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="RAG Level 2",
    page_icon="📚",
    layout="wide"
)


# ==========================================================
# SESSION STATE
# ==========================================================

if "benchmark_results" not in st.session_state:
    st.session_state.benchmark_results = []

if "vector_db_ready" not in st.session_state:
    st.session_state.vector_db_ready = False


# ==========================================================
# TITLE
# ==========================================================

st.title("📚 RAG Level 2")

st.write(
    """
Compare embedding models and reasoning LLMs
using multiple uploaded PDF documents.
"""
)


# ==========================================================
# PDF UPLOAD
# ==========================================================

st.header("1. Upload PDFs")

uploaded_files = st.file_uploader(
    "Choose one or more PDF files",
    type="pdf",
    accept_multiple_files=True
)

if uploaded_files:

    os.makedirs(
        UPLOAD_FOLDER,
        exist_ok=True
    )

    # Clear previous uploaded PDFs
    for file in os.listdir(UPLOAD_FOLDER):

        file_path = os.path.join(
            UPLOAD_FOLDER,
            file
        )

        if os.path.isfile(file_path):
            os.remove(file_path)

    # Save uploaded PDFs
    for uploaded_file in uploaded_files:

        save_path = os.path.join(
            UPLOAD_FOLDER,
            uploaded_file.name
        )

        with open(
            save_path,
            "wb"
        ) as f:

            f.write(
                uploaded_file.getbuffer()
            )

    st.success(
        f"{len(uploaded_files)} PDF(s) uploaded successfully."
    )

    st.write("Uploaded PDFs:")

    for pdf in uploaded_files:

        st.write(f"• {pdf.name}")


# ==========================================================
# EMBEDDING MODEL
# ==========================================================

st.header("2. Embedding Model")

embedding_model = st.selectbox(
    "Select Embedding Model",
    [
        "minilm",
        "bge"
    ],
    format_func=lambda x: {
        "minilm": "MiniLM",
        "bge": "BGE"
    }[x]
)


# ==========================================================
# LLM
# ==========================================================

st.header("3. Reasoning LLM")

llm_model = st.selectbox(
    "Select LLM",
    [
        "llama3.1",
        "gemma",
        "llama3.3"
    ],
    format_func=lambda x: {
        "llama3.1": "Llama 3.1",
        "gemma": "Gemma",
        "llama3.3": "Llama 3.3"
    }[x]
)
# ==========================================================
# CHUNKING CONFIGURATION
# ==========================================================

st.header("4. Chunking Configuration")

chunk_size = st.slider(
    "Chunk Size",
    min_value=200,
    max_value=2000,
    value=1000,
    step=100,
    help="Size of each text chunk."
)

chunk_overlap = st.slider(
    "Chunk Overlap",
    min_value=0,
    max_value=500,
    value=200,
    step=50,
    help="Number of overlapping characters."
)


# ==========================================================
# RETRIEVAL CONFIGURATION
# ==========================================================

st.header("5. Retrieval Configuration")

top_k = st.slider(
    "Top-K Retrieved Chunks",
    min_value=1,
    max_value=10,
    value=3,
    step=1
)


# ==========================================================
# BUILD VECTOR DATABASE
# ==========================================================

st.header("6. Build Vector Database")

if st.button(
    "Build Vector Database",
    type="primary"
):

    if not uploaded_files:

        st.warning(
            "Please upload at least one PDF."
        )

    else:

        try:

            with st.spinner(
                "Creating vector database..."
            ):

                create_vectorstore(
                    embedding_model=embedding_model,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap
                )

            st.session_state.vector_db_ready = True

            st.success(
                "Vector Database Created Successfully!"
            )

        except Exception as e:

            st.error(
                f"Error: {e}"
            )


# ==========================================================
# ASK QUESTION
# ==========================================================

st.header("7. Ask a Question")

question = st.text_input(
    "Enter your question"
)


if st.button(
    "Get Answer",
    type="primary"
):

    if not st.session_state.vector_db_ready:

        st.warning(
            "Please build the vector database first."
        )

    elif question.strip() == "":

        st.warning(
            "Please enter a question."
        )

    else:

        with st.spinner(
            "Generating answer..."
        ):

            (
                answer,
                response_time,
                retrieved_chunks,
                source_pdfs
            ) = ask_question(
                question,
                embedding_model,
                llm_model,
                top_k
            )
                    # ==========================================================
        # ANSWER
        # ==========================================================

        st.subheader("Answer")

        st.write(answer)

        # ==========================================================
        # SOURCE PDFS
        # ==========================================================

        st.subheader("Source PDFs")

        if source_pdfs:

            for pdf in source_pdfs:

                st.write(f"• {pdf}")

        else:

            st.info(
                "No source PDFs found."
            )

        # ==========================================================
        # RETRIEVED CHUNKS
        # ==========================================================

        st.subheader("Retrieved Chunks")

        if retrieved_chunks:

            for index, chunk in enumerate(
                retrieved_chunks,
                start=1
            ):

                with st.expander(
                    f"Chunk {index}"
                ):

                    st.write(chunk)

        else:

            st.info(
                "No chunks retrieved."
            )

        # ==========================================================
        # RESPONSE TIME
        # ==========================================================

        st.subheader("Response Time")

        st.success(
            f"{response_time:.2f} seconds"
        )

        # ==========================================================
        # SAVE BENCHMARK
        # ==========================================================

        st.session_state.benchmark_results.append(
            {
                "Embedding Model": embedding_model,
                "Chunk Size": chunk_size,
                "Chunk Overlap": chunk_overlap,
                "Top-K": top_k,
                "LLM": llm_model,
                "Response Time (s)": response_time
            }
        )
        # ==========================================================
# BENCHMARK RESULTS
# ==========================================================

st.divider()

st.header("📊 Benchmark Results")

if st.session_state.benchmark_results:

    df = pd.DataFrame(
        st.session_state.benchmark_results
    )

    # Make names more readable
    df["Embedding Model"] = df["Embedding Model"].replace(
        {
            "minilm": "MiniLM",
            "bge": "BGE"
        }
    )

    df["LLM"] = df["LLM"].replace(
        {
            "llama3.1": "Llama 3.1",
            "gemma": "Gemma",
            "llama3.3": "Llama 3.3"
        }
    )

    st.dataframe(
        df,
        use_container_width=True
    )

    # --------------------------------------
    # Fastest Configuration
    # --------------------------------------

    fastest = df.loc[
        df["Response Time (s)"].idxmin()
    ]

    st.success(
        f"""
🏆 Fastest Configuration

Embedding : {fastest['Embedding Model']}

LLM : {fastest['LLM']}

Chunk Size : {fastest['Chunk Size']}

Chunk Overlap : {fastest['Chunk Overlap']}

Top-K : {fastest['Top-K']}

Response Time : {fastest['Response Time (s)']:.2f} seconds
"""
    )

else:

    st.info(
        "No benchmark results yet."
    )