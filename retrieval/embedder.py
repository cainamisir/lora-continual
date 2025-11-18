"""Task embedding for semantic retrieval."""

import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Union


class TaskEmbedder:
    """Embeds task descriptions for semantic similarity matching."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initialize the embedding model.

        Args:
            model_name: Name of the sentence transformer model
        """
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        print(f"Embedding dimension: {self.embedding_dim}")

    def embed(self, text: Union[str, List[str]]) -> np.ndarray:
        """
        Embed one or more text strings.

        Args:
            text: Single string or list of strings

        Returns:
            Numpy array of shape (embedding_dim,) or (n, embedding_dim)
        """
        embeddings = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True  # Normalize for cosine similarity
        )
        return embeddings

    def embed_task(self, task: str) -> np.ndarray:
        """Embed a single task description."""
        return self.embed(task)

    def similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings.

        Args:
            emb1: First embedding vector
            emb2: Second embedding vector

        Returns:
            Similarity score between 0 and 1
        """
        return float(np.dot(emb1, emb2))  # Already normalized

    def batch_similarity(self, query_emb: np.ndarray, candidate_embs: np.ndarray) -> np.ndarray:
        """
        Compute similarity between query and multiple candidates.

        Args:
            query_emb: Query embedding of shape (embedding_dim,)
            candidate_embs: Candidate embeddings of shape (n, embedding_dim)

        Returns:
            Array of similarity scores of shape (n,)
        """
        return np.dot(candidate_embs, query_emb)
