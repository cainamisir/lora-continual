"""LoRA matching and retrieval logic."""

import numpy as np
from typing import Optional, Tuple, List
from ..models.lora_manager import LoRAManager


class LoRAMatcher:
    """Matches tasks to appropriate LoRA adapters."""

    def __init__(self, lora_manager: LoRAManager, embedder, config):
        """
        Initialize the matcher.

        Args:
            lora_manager: LoRAManager instance
            embedder: TaskEmbedder instance
            config: Configuration object
        """
        self.lora_manager = lora_manager
        self.embedder = embedder
        self.config = config

    def find_best_lora(self, task_embedding: np.ndarray) -> Tuple[Optional[str], float]:
        """
        Find the best matching LoRA for a task.

        Args:
            task_embedding: Embedding of the task description

        Returns:
            Tuple of (lora_id, similarity_score) or (None, 0.0) if no good match
        """
        all_loras = self.lora_manager.get_all_loras()

        if not all_loras:
            return None, 0.0

        # Compute similarities to all LoRA centroids
        best_lora_id = None
        best_similarity = 0.0

        for lora in all_loras:
            similarity = self.embedder.similarity(
                task_embedding,
                lora.centroid_embedding
            )

            if similarity > best_similarity:
                best_similarity = similarity
                best_lora_id = lora.lora_id

        # Check if best match exceeds threshold
        if best_similarity < self.config.similarity_threshold:
            return None, best_similarity

        return best_lora_id, best_similarity

    def find_top_k_loras(self, task_embedding: np.ndarray, k: int = 3) -> List[Tuple[str, float]]:
        """
        Find top-k most similar LoRAs.

        Args:
            task_embedding: Embedding of the task description
            k: Number of LoRAs to return

        Returns:
            List of (lora_id, similarity) tuples, sorted by similarity
        """
        all_loras = self.lora_manager.get_all_loras()

        if not all_loras:
            return []

        similarities = []
        for lora in all_loras:
            similarity = self.embedder.similarity(
                task_embedding,
                lora.centroid_embedding
            )
            similarities.append((lora.lora_id, similarity))

        # Sort by similarity and return top-k
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:k]

    def should_create_new_lora(
        self,
        task_embedding: np.ndarray,
        best_similarity: float
    ) -> bool:
        """
        Decide whether to create a new LoRA or update existing.

        Args:
            task_embedding: Embedding of the task
            best_similarity: Similarity to best matching LoRA

        Returns:
            True if should create new LoRA, False if should update existing
        """
        # No LoRAs exist
        if not self.lora_manager.get_all_loras():
            return True

        # Similarity below threshold
        if best_similarity < self.config.similarity_threshold:
            return True

        return False

    def get_lora_statistics(self) -> dict:
        """Get statistics about current LoRAs."""
        all_loras = self.lora_manager.get_all_loras()

        if not all_loras:
            return {
                "total_loras": 0,
                "total_usage": 0,
                "avg_success_rate": 0.0
            }

        total_usage = sum(lora.usage_count for lora in all_loras)
        avg_success_rate = np.mean([lora.success_rate for lora in all_loras])

        return {
            "total_loras": len(all_loras),
            "total_usage": total_usage,
            "avg_success_rate": float(avg_success_rate),
            "most_used": max(all_loras, key=lambda x: x.usage_count).lora_id,
            "best_performer": max(all_loras, key=lambda x: x.success_rate).lora_id
        }
