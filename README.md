# LoRA Retriever - Continual Learning System

A continual learning system that retrieves and updates task-specific LoRA adapters in real-time.

## Architecture

**Core Loop:**
1. Task arrives → Embed task description
2. Retrieve best matching LoRA via semantic similarity
3. Execute task with base model + LoRA (or base only)
4. Evaluate success/failure
5. **Immediately finetune** relevant LoRA with new interaction
6. Update LoRA index

**Key Features:**
- Semantic LoRA retrieval using embeddings
- Continual learning with experience replay
- Training on both successes and failures (with negative weighting)
- Adaptive training steps based on loss convergence
- Automatic LoRA lifecycle management (creation, merging, pruning)

## Project Structure

```
lora_retriever/
├── agent/          # Task execution and evaluation
├── retrieval/      # LoRA retrieval system
├── training/       # Continual learning logic
├── models/         # Model and LoRA management
├── storage/        # Data persistence
└── config.py       # System configuration
```

## Quick Start

```python
from lora_retriever import LoRARetriever

# Initialize system
retriever = LoRARetriever(
    base_model="meta-llama/Llama-3.2-1B",
    lora_rank=8,
    similarity_threshold=0.7
)

# Process tasks
for task in tasks:
    response, success = retriever.process(task)
    # LoRA automatically updated after each interaction
```

## Configuration

Key parameters:
- `lora_rank`: LoRA rank (4-16, lower = faster)
- `similarity_threshold`: When to create new vs update existing LoRA (0.5-0.9)
- `replay_buffer_size`: Number of examples to replay (10-50)
- `negative_weight`: Weight for failed examples (-1.0 to 0)
- `loss_threshold`: Stopping criterion for adaptive training
