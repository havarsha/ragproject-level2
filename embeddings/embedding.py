from langchain_huggingface import HuggingFaceEmbeddings


def get_embedding(model_name):
    """
    Returns the selected embedding model.
    """

    if model_name == "minilm":
        return HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

    elif model_name == "bge":
        return HuggingFaceEmbeddings(
            model_name="BAAI/bge-small-en-v1.5"
        )

    else:
        raise ValueError(f"Unsupported embedding model: {model_name}")