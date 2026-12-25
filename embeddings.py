
from sentence_transformers import SentenceTransformer
import numpy as np


MODEL_NAME = "all-MiniLM-L6-v2"


def load_model():
    """
    Load the pretrained embedding model.
    """
    return SentenceTransformer(MODEL_NAME)


def generate_embeddings(
    chunks: list[dict],
    model: SentenceTransformer
) -> np.ndarray:
    """
    Convert text chunks into numerical embeddings.
    """

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings
