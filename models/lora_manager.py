"""LoRA lifecycle management - tracking, pruning, merging."""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import json
import os
from datetime import datetime


@dataclass
class LoRAMetadata:
    """Metadata for a LoRA adapter."""
    lora_id: str
    path: str
    centroid_embedding: np.ndarray
    replay_buffer: List[dict] = field(default_factory=list)
    usage_count: int = 0
    success_count: int = 0
    failure_count: int = 0
    created_at: float = field(default_factory=lambda: datetime.now().timestamp())
    last_updated: float = field(default_factory=lambda: datetime.now().timestamp())
    parent_lora: Optional[str] = None

    @property
    def success_rate(self) -> float:
        """Calculate success rate."""
        total = self.success_count + self.failure_count
        return self.success_count / total if total > 0 else 0.0

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "lora_id": self.lora_id,
            "path": self.path,
            "centroid_embedding": self.centroid_embedding.tolist(),
            "replay_buffer": self.replay_buffer,
            "usage_count": self.usage_count,
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "created_at": self.created_at,
            "last_updated": self.last_updated,
            "parent_lora": self.parent_lora
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LoRAMetadata":
        """Load from dictionary."""
        data["centroid_embedding"] = np.array(data["centroid_embedding"])
        return cls(**data)


class LoRAManager:
    """Manages the lifecycle of LoRA adapters."""

    def __init__(self, config):
        self.config = config
        self.loras: Dict[str, LoRAMetadata] = {}
        self.metadata_path = os.path.join(config.lora_storage_dir, "metadata.json")
        self.load_metadata()

    def load_metadata(self):
        """Load LoRA metadata from disk."""
        if os.path.exists(self.metadata_path):
            with open(self.metadata_path, "r") as f:
                data = json.load(f)
                self.loras = {
                    k: LoRAMetadata.from_dict(v) for k, v in data.items()
                }
            print(f"Loaded {len(self.loras)} LoRA metadata records")

    def save_metadata(self):
        """Save LoRA metadata to disk."""
        os.makedirs(self.config.lora_storage_dir, exist_ok=True)
        data = {k: v.to_dict() for k, v in self.loras.items()}
        with open(self.metadata_path, "w") as f:
            json.dump(data, f, indent=2)

    def create_lora(self, lora_id: str, centroid_embedding: np.ndarray) -> LoRAMetadata:
        """Create a new LoRA metadata entry."""
        path = os.path.join(self.config.lora_storage_dir, lora_id)
        metadata = LoRAMetadata(
            lora_id=lora_id,
            path=path,
            centroid_embedding=centroid_embedding
        )
        self.loras[lora_id] = metadata
        self.save_metadata()
        return metadata

    def update_lora(self, lora_id: str, interaction: dict, success: bool):
        """Update LoRA metadata after use."""
        if lora_id not in self.loras:
            raise ValueError(f"LoRA {lora_id} not found")

        lora = self.loras[lora_id]
        lora.usage_count += 1
        lora.last_updated = datetime.now().timestamp()

        if success:
            lora.success_count += 1
        else:
            lora.failure_count += 1

        # Update replay buffer
        lora.replay_buffer.append(interaction)
        if len(lora.replay_buffer) > self.config.replay_buffer_size:
            lora.replay_buffer = lora.replay_buffer[-self.config.replay_buffer_size:]

        self.save_metadata()

    def update_centroid(self, lora_id: str, new_embedding: np.ndarray, alpha: float = 0.1):
        """Update LoRA centroid with exponential moving average."""
        if lora_id not in self.loras:
            raise ValueError(f"LoRA {lora_id} not found")

        lora = self.loras[lora_id]
        lora.centroid_embedding = (
            (1 - alpha) * lora.centroid_embedding + alpha * new_embedding
        )
        self.save_metadata()

    def get_all_loras(self) -> List[LoRAMetadata]:
        """Get all LoRA metadata."""
        return list(self.loras.values())

    def get_lora(self, lora_id: str) -> Optional[LoRAMetadata]:
        """Get specific LoRA metadata."""
        return self.loras.get(lora_id)

    def should_prune(self, interaction_count: int) -> bool:
        """Check if pruning should be performed."""
        return (interaction_count % self.config.prune_interval == 0 and
                len(self.loras) > self.config.max_loras)

    def prune_loras(self) -> List[str]:
        """Prune underperforming or redundant LoRAs."""
        if len(self.loras) <= self.config.max_loras:
            return []

        # Sort by usage and success rate
        sorted_loras = sorted(
            self.loras.values(),
            key=lambda x: (x.usage_count, x.success_rate)
        )

        # Remove least used LoRAs
        to_remove = sorted_loras[:len(self.loras) - self.config.max_loras]
        removed_ids = []

        for lora in to_remove:
            if lora.usage_count < self.config.min_lora_usage:
                del self.loras[lora.lora_id]
                removed_ids.append(lora.lora_id)
                # Optionally archive instead of delete
                # os.rename(lora.path, lora.path + ".archived")

        if removed_ids:
            self.save_metadata()
            print(f"Pruned {len(removed_ids)} LoRAs")

        return removed_ids

    def find_similar_loras(self, embedding: np.ndarray, threshold: float) -> List[Tuple[str, float]]:
        """Find LoRAs with similar centroids."""
        similar = []
        for lora_id, lora in self.loras.items():
            similarity = self._cosine_similarity(embedding, lora.centroid_embedding)
            if similarity > threshold:
                similar.append((lora_id, similarity))

        return sorted(similar, key=lambda x: x[1], reverse=True)

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    def merge_loras(self, lora_id1: str, lora_id2: str) -> str:
        """Merge two similar LoRAs (placeholder - actual merging is complex)."""
        # This is a simplified version - real LoRA merging requires weight averaging
        lora1 = self.loras[lora_id1]
        lora2 = self.loras[lora_id2]

        # Keep the one with higher usage
        if lora1.usage_count >= lora2.usage_count:
            keeper, removed = lora1, lora2
        else:
            keeper, removed = lora2, lora1

        # Merge metadata
        keeper.usage_count += removed.usage_count
        keeper.success_count += removed.success_count
        keeper.failure_count += removed.failure_count
        keeper.replay_buffer.extend(removed.replay_buffer)
        keeper.replay_buffer = keeper.replay_buffer[-self.config.replay_buffer_size:]

        # Update centroid
        keeper.centroid_embedding = (keeper.centroid_embedding + removed.centroid_embedding) / 2

        # Remove the other LoRA
        del self.loras[removed.lora_id]
        self.save_metadata()

        print(f"Merged {removed.lora_id} into {keeper.lora_id}")
        return keeper.lora_id
