# Dataset Guide for LoRA Retriever

## Quick Start

```bash
# Install dataset dependencies
pip install datasets

# Run with mixed datasets (recommended for testing LoRA specialization)
python examples/run_with_datasets.py --mode mixed

# Run with single dataset
python examples/run_with_datasets.py --mode single --dataset gsm8k --limit 50
```

## Available Datasets

### 1. **GSM8K** - Grade School Math ⭐ Recommended
- **Type**: Mathematical reasoning
- **Size**: 8.5K training, 1K test
- **Task**: Solve word problems
- **Evaluation**: Exact numerical match
- **Why use it**: Clear success criteria, diverse problem types

```python
from datasets import DatasetLoader
examples = DatasetLoader.load_gsm8k(limit=50)
```

**Example:**
```
Task: "James decides to run 3 sprints 3 times a week. He runs 60 meters each sprint.
How many total meters does he run a week?"

Ground Truth: "540"
```

### 2. **HumanEval** - Code Generation ⭐ Recommended
- **Type**: Python programming
- **Size**: 164 problems
- **Task**: Complete function implementations
- **Evaluation**: Pass unit tests
- **Why use it**: Executable validation, real-world coding

```python
examples = DatasetLoader.load_humaneval(limit=50)
```

**Example:**
```
Task: "Complete this Python function:
def has_close_elements(numbers: List[float], threshold: float) -> bool:
    \"\"\" Check if in given list of numbers, are any two numbers closer to each other than
    given threshold.
    \"\"\"
"

Ground Truth: [function implementation]
```

### 3. **SQuAD v2** - Reading Comprehension
- **Type**: Question answering
- **Size**: 100K+ questions
- **Task**: Answer questions from context
- **Evaluation**: F1/EM with gold answers
- **Why use it**: Natural language understanding

```python
examples = DatasetLoader.load_squad(limit=50)
```

**Example:**
```
Task: "Context: The Normans (Norman: Nourmands; French: Normands; Latin: Normanni)
were the people who in the 10th and 11th centuries gave their name to Normandy...

Question: When were the Normans in Normandy?

Answer:"

Ground Truth: "10th and 11th centuries"
```

### 4. **ARC** - Science Questions
- **Type**: Multiple choice reasoning
- **Size**: 7,787 questions (Challenge: 2,590)
- **Task**: Answer science questions
- **Evaluation**: Correct choice
- **Why use it**: Tests reasoning ability

```python
examples = DatasetLoader.load_arc(difficulty="Challenge", limit=50)
```

**Example:**
```
Task: "Which of these do scientists offer as the most recent explanation as to why
many plants and animals died out at the end of the Mesozoic era?

A. worldwide disease
B. global mountain building
C. rise of mammals that killed off other animals
D. impact of an asteroid created dust that blocked the sunlight

Answer (letter only):"

Ground Truth: "D"
```

### 5. **CommonsenseQA** - Common Sense Reasoning
- **Type**: Multiple choice
- **Size**: 12,247 questions
- **Task**: Answer commonsense questions
- **Evaluation**: Correct choice

```python
examples = DatasetLoader.load_commonsense_qa(limit=50)
```

## Mixed Dataset (Recommended) 🌟

The `create_mixed_dataset()` function loads samples from all datasets:

```python
examples = DatasetLoader.create_mixed_dataset(samples_per_type=20)
# Returns 80-100 examples across: math, code, QA, reasoning
```

**Why mixed is best for LoRA Retriever:**
1. Tests LoRA specialization (different LoRAs for different task types)
2. Tests retrieval quality (similar tasks should reuse LoRAs)
3. Tests continual learning (adaptation over time)
4. Realistic usage pattern

## Dataset Comparison

| Dataset | Size | Difficulty | Validation | Best For |
|---------|------|------------|------------|----------|
| **GSM8K** | 8.5K | Medium | Exact match | Testing basic reasoning |
| **HumanEval** | 164 | Hard | Unit tests | Code generation |
| **SQuAD** | 100K+ | Easy-Medium | F1/EM | Reading comprehension |
| **ARC** | 7.7K | Hard | Multiple choice | Scientific reasoning |
| **CommonsenseQA** | 12K | Medium | Multiple choice | Common sense |

## Custom Dataset Integration

Want to use your own dataset? Here's the format:

```python
def load_my_dataset() -> List[Dict]:
    """Load your custom dataset."""

    def validator(task: str, response: str, ground_truth: str) -> Tuple[bool, Optional[str]]:
        """Your custom validation logic."""
        if ground_truth.lower() in response.lower():
            return True, None
        return False, f"Expected {ground_truth}"

    examples = []
    for item in my_data:
        examples.append({
            'task': item['question'],  # Required
            'ground_truth': item['answer'],  # Optional but useful
            'validator': lambda t, r: validator(t, r, item['answer']),  # Required
            'category': 'my_category'  # Optional but useful for analysis
        })

    return examples
```

Then use it:
```python
from lora_retriever import LoRARetriever

retriever = LoRARetriever()
examples = load_my_dataset()

for example in examples:
    response, success = retriever.process(
        example['task'],
        validator_fn=example['validator']
    )
```

## Installation

```bash
# Core dependencies
pip install -r requirements.txt

# Dataset library
pip install datasets

# Optional: for BigBench
pip install bigbench

# Optional: for LM Eval Harness
pip install lm-eval
```

## Running Experiments

### Experiment 1: Test LoRA Specialization
```bash
python examples/run_with_datasets.py --mode mixed
```
Expected: Different LoRAs created for math vs code vs QA tasks

### Experiment 2: Test Continual Learning on Single Domain
```bash
python examples/run_with_datasets.py --mode single --dataset gsm8k --limit 100
```
Expected: Initially poor performance, improving as LoRA adapts

### Experiment 3: Compare Before/After
```python
# Run twice and compare stats
# First run: cold start
# Second run: warm start with existing LoRAs
```

## Best Practices

1. **Start small**: Test with 10-20 examples per category first
2. **Use mixed datasets**: Best for validating LoRA specialization
3. **Check validators**: Ensure they match your evaluation criteria
4. **Monitor categories**: Track which LoRAs specialize in what
5. **Iterate on config**: Adjust `similarity_threshold` based on results

## Expected Results

With default config and mixed dataset:

- **LoRAs created**: 3-8 (one per major task type)
- **Success rate**:
  - Cold start (first 10): 20-40%
  - After adaptation (50+): 40-70%
  - Varies heavily by base model capability
- **LoRA reuse**: 60-80% of tasks reuse existing LoRA
- **Specialization**: Clear clustering by task type

## Troubleshooting

**Q: Low success rates across all datasets**
- Check base model capability (try larger model)
- Adjust evaluation criteria (may be too strict)
- Increase `lora_rank` (8 → 16)

**Q: Too many LoRAs created**
- Increase `similarity_threshold` (0.7 → 0.8)
- Check if embedder is working (similar tasks should have similar embeddings)

**Q: No LoRA reuse**
- Lower `similarity_threshold` (0.7 → 0.6)
- Check task diversity (very different tasks need different LoRAs)

**Q: Dataset loading fails**
- Run `pip install datasets`
- Some datasets require authentication: `huggingface-cli login`
- Check internet connection for download

## Advanced: LM Evaluation Harness

For comprehensive evaluation:

```python
from lm_eval import evaluator, tasks

# Available tasks
task_list = tasks.get_task_dict(["hellaswag", "arc_easy", "mmlu"])

# This provides standardized evaluation but requires more setup
# See: https://github.com/EleutherAI/lm-evaluation-harness
```

## Citation

If using these datasets in research:

```bibtex
@article{cobbe2021gsm8k,
  title={Training Verifiers to Solve Math Word Problems},
  author={Cobbe, Karl and others},
  journal={arXiv preprint arXiv:2110.14168},
  year={2021}
}

@article{chen2021humaneval,
  title={Evaluating Large Language Models Trained on Code},
  author={Chen, Mark and others},
  journal={arXiv preprint arXiv:2107.03374},
  year={2021}
}
```
