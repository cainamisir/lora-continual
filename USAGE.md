# Usage Guide

## Quick Start

```python
from lora_retriever import LoRARetriever, LoRARetrieverConfig

# 1. Initialize with default config
retriever = LoRARetriever()

# 2. Process tasks - system learns continuously
response, success = retriever.process("Write a function to reverse a string")

# 3. Keep processing - LoRAs adapt automatically
response, success = retriever.process("Reverse a linked list")  # Similar task, might reuse LoRA
response, success = retriever.process("Explain quantum computing")  # Different task, new LoRA
```

## Custom Configuration

```python
config = LoRARetrieverConfig(
    # Model settings
    base_model="meta-llama/Llama-3.2-3B",  # Change model
    lora_rank=4,  # Smaller rank = faster training

    # Retrieval settings
    similarity_threshold=0.8,  # Higher = more new LoRAs

    # Training settings
    learning_rate=2e-4,
    min_training_steps=3,
    max_training_steps=50,
    loss_threshold=0.01,

    # Continual learning
    replay_buffer_size=30,  # More examples = better memory
    negative_weight=-0.3,  # How much to learn from failures

    # Storage
    lora_storage_dir="./my_loras",
    interactions_db="./my_data.db"
)

retriever = LoRARetriever(config)
```

## Dataset Format

The system automatically manages the dataset in a hybrid format:

```python
# Each interaction is stored as:
{
    "task": "Your task description",
    "response": "Model's response",
    "success": True/False,
    "lora_used": "lora_abc123_20240101_120000",
    "timestamp": 1234567890.0
}

# During training, converted to:
{
    "prompt": "Your task description",
    "completion": "Model's response",
    "weight": 1.0 (success) or -0.5 (failure)
}
```

## Custom Task Evaluation

By default, the system uses heuristic evaluation. For better accuracy, provide a custom validator:

```python
def my_validator(task: str, response: str) -> tuple[bool, str | None]:
    """
    Custom validator for your specific use case.

    Returns:
        (success: bool, failure_reason: str | None)
    """
    # Example: Check if response contains expected keywords
    if "def " in response and "return" in response:
        return True, None
    else:
        return False, "Missing function definition"

# Use it
response, success = retriever.process(
    "Write a Python function",
    validator_fn=my_validator
)
```

## Advanced: Using with Ground Truth

```python
# If you have labeled data
ground_truth_responses = {
    "What is 2+2?": "4",
    "Capital of France?": "Paris"
}

for task, expected in ground_truth_responses.items():
    def validator(t, r):
        return retriever.evaluator.evaluate_with_ground_truth(t, r, expected)

    response, success = retriever.process(task, validator_fn=validator)
```

## Monitoring and Statistics

```python
# Get real-time statistics
stats = retriever.get_statistics()
print(f"LoRAs created: {stats['loras']['total_loras']}")
print(f"Success rate: {stats['interactions']['success_rate']:.1%}")

# Access interaction history
all_interactions = retriever.store.get_all_interactions(limit=100)
for interaction in all_interactions:
    print(f"{interaction['task']} -> {interaction['success']}")

# See LoRA performance
lora_id = "lora_abc123_20240101_120000"
lora_metadata = retriever.lora_manager.get_lora(lora_id)
print(f"Usage: {lora_metadata.usage_count}")
print(f"Success rate: {lora_metadata.success_rate:.1%}")
```

## Key Parameters to Tune

### `similarity_threshold` (0.5-0.9)
- **Lower (0.5-0.6)**: Updates existing LoRAs more often, fewer total LoRAs
- **Higher (0.8-0.9)**: Creates more specialized LoRAs, higher diversity
- **Default: 0.7** - balanced

### `replay_buffer_size` (10-50)
- **Smaller (10-20)**: Faster training, risk of forgetting
- **Larger (30-50)**: Better memory, slower training
- **Default: 20** - balanced

### `lora_rank` (4-16)
- **Smaller (4-8)**: Faster training, less expressive
- **Larger (12-16)**: Slower training, more capacity
- **Default: 8** - good for most tasks

### `negative_weight` (-1.0 to 0.0)
- **-1.0**: Strong negative signal from failures
- **-0.3**: Gentle discouragement
- **0.0**: Ignore failures completely
- **Default: -0.5** - moderate

### Training Steps
- `min_training_steps`: 5-10 (ensure some learning)
- `max_training_steps`: 50-200 (prevent overfitting)
- `loss_threshold`: 0.001-0.05 (stop when converged)

## Workflow Patterns

### Pattern 1: Batch Processing
```python
tasks = load_tasks_from_file("tasks.txt")
for task in tasks:
    response, success = retriever.process(task)
    # System automatically learns after each task
```

### Pattern 2: Interactive Loop
```python
while True:
    task = input("Enter task: ")
    if task == "quit":
        break

    response, success = retriever.process(task)
    print(f"Response: {response}")
    print(f"Success: {success}")
```

### Pattern 3: A/B Testing
```python
# Compare base model vs continual learning
retriever_control = LoRARetriever()  # Always uses base model
retriever_adaptive = LoRARetriever()  # Uses LoRAs

for task in test_tasks:
    r1, s1 = retriever_control.process(task)
    r2, s2 = retriever_adaptive.process(task)
    # Compare s1 vs s2
```

## Troubleshooting

**Problem**: LoRAs not being created
- Check `similarity_threshold` - lower it
- Ensure tasks are sufficiently different

**Problem**: Training too slow
- Reduce `lora_rank` (try 4)
- Reduce `max_training_steps` (try 20)
- Reduce `replay_buffer_size`

**Problem**: Catastrophic forgetting
- Increase `replay_buffer_size`
- Lower `learning_rate`
- Increase `similarity_threshold` (create more LoRAs)

**Problem**: Low success rate
- Check task evaluation logic
- Use custom validators
- Ensure base model is capable
- Try larger `lora_rank`

## System Architecture

```
Task → Embed → Retrieve LoRA → Execute → Evaluate → Train → Store
         ↓                                              ↑
    [Embedder]                                    [Trainer]
         ↓                                              ↑
    [Matcher] ←→ [LoRAManager]                         |
                       ↓                                |
                 [Metadata Store] ←→ [Interaction Store]
```

## Best Practices

1. **Start small**: Begin with `lora_rank=4` and `max_training_steps=20`
2. **Monitor stats**: Check success rate after 50-100 interactions
3. **Tune gradually**: Adjust one parameter at a time
4. **Use validators**: Custom evaluation > heuristics
5. **Prune regularly**: Keep `max_loras` reasonable (50-100)
6. **Backup data**: Save `interactions.db` and `loras/` directory
