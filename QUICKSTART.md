# Quick Start Guide

## Setup (One-Time)

```bash
# 1. Install dependencies
pip install peft sentence-transformers datasets accelerate

# 2. Test setup (optional but recommended)
python test_setup.py

# Should show: "All tests passed! Ready to run experiments."
```

## Run Your First Experiment (5 minutes)

### Option 1: Simple Test
```bash
# Test the system with 5 tasks
python main.py
```

### Option 2: Compare Baseline vs Continual Learning ⭐ RECOMMENDED

```bash
# This answers: Does continual learning help?
cd experiments
python compare_baseline_vs_adaptive.py --dataset humaneval --limit 20

# Results will show:
# - Baseline success rate (no adaptation)
# - Adaptive success rate (with LoRA learning)
# - Improvement percentage
# - Learning curve over time
```

**Expected results** (with small model):
- Baseline: 10-30% success (cold start)
- Adaptive: 15-40% success (learns as it goes)
- Improvement: +5-15% (proves continual learning works!)

## Experiments You Can Run

### 1. **Baseline vs Adaptive** (prove continual learning works)
```bash
python experiments/compare_baseline_vs_adaptive.py --dataset humaneval --limit 50
```
Answers: "Does my system learn and improve?"

### 2. **Learning Curve** (see improvement over time)
```bash
python examples/run_with_datasets.py --mode single --dataset gsm8k --limit 100
```
Watch success rate improve as system learns.

### 3. **LoRA Specialization** (test multi-domain learning)
```bash
python examples/run_with_datasets.py --mode mixed
```
Observe different LoRAs created for math vs code vs QA tasks.

## Quick Configuration Changes

Edit `config.py` or pass to constructor:

```python
from lora_retriever import LoRARetriever, LoRARetrieverConfig

# Faster training (good for testing)
config = LoRARetrieverConfig(
    lora_rank=4,              # Lower = faster (default: 8)
    max_training_steps=20,    # Fewer steps (default: 100)
    replay_buffer_size=10     # Smaller buffer (default: 20)
)

# More aggressive adaptation
config = LoRARetrieverConfig(
    similarity_threshold=0.8,  # Create more LoRAs (default: 0.7)
    learning_rate=3e-4,        # Learn faster (default: 1e-4)
    negative_weight=-0.8       # Penalize failures more (default: -0.5)
)

retriever = LoRARetriever(config)
```

## Understanding Results

### What's a "Good" Result?

With small models (1B-3B params):
- **Baseline**: 10-30% on HumanEval (expected)
- **After learning**: 20-40% (improvement is what matters)
- **Improvement**: +5-20% proves the system works

With larger models (7B+ params):
- **Baseline**: 30-60%
- **After learning**: 40-70%
- **Improvement**: +10-30%

### Key Metrics

1. **Success Rate Improvement**: Adaptive > Baseline ✓
2. **LoRAs Created**: 3-8 for mixed tasks (proves specialization)
3. **Learning Curve**: Should trend upward over time
4. **LoRA Reuse**: 60-80% tasks reuse existing LoRA (proves retrieval works)

## Troubleshooting

**"Out of memory"**
```python
config = LoRARetrieverConfig(
    load_in_8bit=True,    # Already default
    lora_rank=4           # Reduce from 8
)
```

**"Training too slow"**
```python
config = LoRARetrieverConfig(
    max_training_steps=10,  # Reduce from 100
    lora_rank=4             # Smaller LoRA
)
```

**"No improvement observed"**
- Normal! Small models struggle with hard tasks
- Try easier dataset: `--dataset gsm8k` (easier than humaneval)
- Run more tasks: `--limit 100` (more data = more learning)
- Check if LoRAs are being created: Should see 3-8 LoRAs

**"Import error: No module named 'peft'"**
```bash
pip install peft accelerate
```

## Next Steps

1. **Start small**: Run 20 examples to verify everything works
2. **Scale up**: Run 100+ examples for real results
3. **Try datasets**: Test on humaneval (code), gsm8k (math), squad (QA)
4. **Tune config**: Adjust based on your model size and speed needs
5. **Analyze results**: Check which LoRAs specialize in what

## File Overview

```
lora_retriever/
├── main.py                  # Simple example
├── test_setup.py           # Verify installation
├── examples/
│   └── run_with_datasets.py    # Full experiments
└── experiments/
    └── compare_baseline_vs_adaptive.py  # ⭐ Main comparison
```

## Questions?

- See `USAGE.md` for detailed API docs
- See `DATASETS.md` for dataset info
- Check `test_setup.py` output for issues
