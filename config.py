"""Configuration for LoRA Retriever system."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class LoRARetrieverConfig:
    """Main configuration for the LoRA retrieval and continual learning system."""

    # Model settings
    base_model: str = "meta-llama/Llama-3.2-1B"
    device: str = "cuda"  # or "cpu", "mps"
    load_in_8bit: bool = True  # Use QLoRA for memory efficiency

    # LoRA settings
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: list[str] = None  # Will default to common attention modules

    # Retrieval settings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    similarity_threshold: float = 0.7  # Create new LoRA if similarity < this
    top_k_retrieve: int = 1  # Number of LoRAs to consider

    # Training settings
    learning_rate: float = 1e-4
    min_training_steps: int = 5
    max_training_steps: int = 100
    loss_threshold: float = 0.01  # Stop when loss drops below this
    gradient_accumulation_steps: int = 1

    # Continual learning settings
    replay_buffer_size: int = 20  # Examples to replay during update
    negative_weight: float = -0.5  # Weight for failed interactions
    train_on_failures: bool = True

    # LoRA lifecycle management
    max_loras: int = 100  # Maximum number of LoRAs to maintain
    merge_similarity_threshold: float = 0.9  # Merge LoRAs if similarity > this
    min_lora_usage: int = 5  # Min uses before considering for pruning
    prune_interval: int = 50  # Check for pruning every N interactions

    # Storage
    lora_storage_dir: str = "./loras"
    interactions_db: str = "./interactions.db"
    vector_index_path: str = "./lora_index.faiss"

    # Agent evaluation
    max_agent_steps: int = 10
    timeout_seconds: float = 30.0

    def __post_init__(self):
        if self.target_modules is None:
            # Default to common attention modules for LLaMA-style models
            self.target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]


@dataclass
class InteractionRecord:
    """Record of a single task interaction."""
    task: str
    response: str
    success: bool
    lora_used: Optional[str] = None
    timestamp: Optional[float] = None
    failure_reason: Optional[str] = None

    def to_training_example(self, weight: float = 1.0):
        """Convert to format suitable for training."""
        return {
            "prompt": self.task,
            "completion": self.response,
            "weight": weight
        }
