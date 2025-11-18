# Running on GPU Clusters (A100/H100)

## Quick Start on Cluster

### 1. Get Interactive Node
```bash
# Example for SLURM cluster
srun --partition=gpu --gres=gpu:a100:1 --mem=32G --time=4:00:00 --pty bash

# Or for H100
srun --partition=gpu --gres=gpu:h100:1 --mem=64G --time=4:00:00 --pty bash
```

### 2. Setup Environment
```bash
# Load modules (adjust for your cluster)
module load cuda/12.1
module load python/3.10

# Create environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers peft accelerate bitsandbytes sentence-transformers datasets

# Clone and enter repo
cd lora_retriever
```

### 3. Run Experiment
```bash
# Quick test
python experiments/compare_baseline_vs_adaptive.py --dataset humaneval --limit 50

# Full run
python experiments/compare_baseline_vs_adaptive.py --dataset humaneval --limit 164
```

---

## Model Size Guide for A100/H100

### **A100 (40GB)** 💰 Most Common

| Model Size | Memory Usage | Can Run? | Speed | Recommended |
|------------|--------------|----------|-------|-------------|
| **1B** (Llama-3.2-1B) | ~2-4GB | ✅ Easy | Very Fast | Testing only |
| **3B** (Llama-3.2-3B) | ~6-10GB | ✅ Easy | Fast | ⭐ Great for experiments |
| **7B** (Llama-3.1-7B) | ~14-20GB | ✅ Good | Medium | ⭐⭐ Best choice |
| **8B** (Llama-3.1-8B) | ~16-22GB | ✅ Good | Medium | ⭐⭐ Best choice |
| **13B** | ~26-35GB | ⚠️ Tight | Slow | Needs 8-bit |
| **70B** | Too large | ❌ No | - | Need multiple GPUs |

**Recommendation for A100 40GB**: **Llama-3.1-8B** or **Llama-2-7B**

### **A100 (80GB)** 💎 High Memory

| Model Size | Memory Usage | Can Run? | Speed | Recommended |
|------------|--------------|----------|-------|-------------|
| **7-8B** | ~14-22GB | ✅✅ Plenty | Fast | Good baseline |
| **13B** | ~26-35GB | ✅ Good | Medium | ⭐ Great performance |
| **30B** | ~60-70GB | ✅ Tight | Slow | Research quality |
| **70B** | Too large | ⚠️ 8-bit only | Very Slow | Needs quantization |

**Recommendation for A100 80GB**: **Llama-2-13B** or **Mistral-7B**

### **H100 (80GB)** 🚀 Fastest

Same capacity as A100-80GB but 2-3x faster training.

**Recommendation**: **Llama-3.1-8B** (fast) or **Llama-2-13B** (quality)

---

## Recommended Model Configurations

### **For A100 40GB** (Most Common) ⭐

```python
# config.py or pass to constructor
config = LoRARetrieverConfig(
    base_model="meta-llama/Llama-3.1-8B",  # or "meta-llama/Llama-2-7b-hf"
    device="cuda",
    load_in_8bit=True,  # Important for fitting in memory

    # LoRA settings
    lora_rank=16,  # Can afford higher rank
    lora_alpha=32,

    # Training
    learning_rate=2e-4,
    max_training_steps=50,
    replay_buffer_size=30,

    # Continual learning
    similarity_threshold=0.7,
    negative_weight=-0.5
)
```

**Expected performance**:
- Training: ~5-10 sec per LoRA update
- Inference: ~1-3 sec per task
- Full HumanEval (164 examples): ~30-60 minutes

### **For H100 80GB** (Fastest) 🚀

```python
config = LoRARetrieverConfig(
    base_model="meta-llama/Llama-3.1-8B",  # or 13B
    device="cuda",
    load_in_8bit=False,  # Use full precision for speed

    # Larger LoRA for better performance
    lora_rank=32,
    lora_alpha=64,

    # More aggressive training
    learning_rate=3e-4,
    max_training_steps=100,
    replay_buffer_size=50,

    similarity_threshold=0.7
)
```

**Expected performance**:
- Training: ~2-5 sec per LoRA update
- Inference: ~0.5-1 sec per task
- Full HumanEval: ~15-30 minutes

### **Budget Option** (Any GPU, even V100/T4)

```python
config = LoRARetrieverConfig(
    base_model="meta-llama/Llama-3.2-1B",  # Tiny but fast
    device="cuda",
    load_in_8bit=True,

    lora_rank=4,  # Minimal
    learning_rate=1e-4,
    max_training_steps=20,

    similarity_threshold=0.7
)
```

---

## SLURM Batch Job Script

For non-interactive runs:

```bash
#!/bin/bash
#SBATCH --job-name=lora_retriever
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/experiment_%j.out
#SBATCH --error=logs/experiment_%j.err

# Setup
module load cuda/12.1
module load python/3.10
source venv/bin/activate

cd $SLURM_SUBMIT_DIR

# Run experiment
python experiments/compare_baseline_vs_adaptive.py \
    --dataset humaneval \
    --limit 164

echo "Job completed at $(date)"
```

Submit with:
```bash
mkdir -p logs
sbatch run_experiment.sh
```

---

## Model Recommendations by Use Case

### **Best for Experiments** (A100 40GB)
```python
base_model = "meta-llama/Llama-3.1-8B"
# Good balance of quality and speed
# ~20GB with 8-bit quantization
# Strong coding ability for HumanEval
```

### **Best for Code** (HumanEval)
```python
base_model = "Qwen/Qwen2.5-Coder-7B-Instruct"
# Specialized for code generation
# ~14GB with 8-bit
# SOTA on HumanEval for size class
```

### **Best for Math** (GSM8K)
```python
base_model = "microsoft/Orca-Math-7B"
# Specialized for math reasoning
# ~14GB with 8-bit
```

### **Best All-Around** (Mixed Dataset)
```python
base_model = "mistralai/Mistral-7B-Instruct-v0.3"
# Strong general performance
# ~14GB with 8-bit
# Good at code, math, and reasoning
```

### **Fastest Option** (Quick Testing)
```python
base_model = "meta-llama/Llama-3.2-1B"
# 2-4GB, super fast
# Good for debugging/testing system
# Lower quality but proves concept
```

---

## Memory Calculation

**Rule of thumb**:
```
Memory = Model_Parameters × 2 bytes (FP16)
         + LoRA_Parameters × 2 bytes
         + Activation_Memory (~4-8GB)
         + Overhead (~2-4GB)
```

**Examples**:
- **7B model**: 7B × 2 = 14GB + 8GB overhead = **~22GB total**
- **8B model**: 8B × 2 = 16GB + 8GB overhead = **~24GB total**
- **13B model**: 13B × 2 = 26GB + 8GB overhead = **~34GB total**

**With 8-bit quantization** (load_in_8bit=True):
- Cut model memory in half
- **7B**: ~11GB + 8GB = **~19GB total** ✅ Fits A100-40GB
- **13B**: ~13GB + 8GB = **~21GB total** ✅ Fits A100-40GB

---

## Monitoring GPU Usage

```bash
# Watch GPU usage during run
watch -n 1 nvidia-smi

# Or log it
nvidia-smi dmon -s u -d 5 > gpu_usage.log &
```

---

## Troubleshooting

### "CUDA out of memory"

**Solutions** (in order):
1. Enable 8-bit quantization: `load_in_8bit=True`
2. Reduce LoRA rank: `lora_rank=8` → `lora_rank=4`
3. Reduce batch size: `gradient_accumulation_steps=1`
4. Use smaller model: `Llama-3.1-8B` → `Llama-3.2-3B`
5. Reduce replay buffer: `replay_buffer_size=20` → `10`

### "Training too slow"

**Solutions**:
1. Reduce training steps: `max_training_steps=100` → `20`
2. Use smaller LoRA: `lora_rank=16` → `8`
3. Smaller replay buffer: `replay_buffer_size=30` → `10`
4. Use H100 instead of A100 (2-3x faster)

### "Model not found"

```bash
# Login to HuggingFace (for gated models like Llama)
pip install huggingface_hub
huggingface-cli login
# Enter your token from: https://huggingface.co/settings/tokens
```

---

## Cost Estimates (Academic Cluster)

Typical cluster costs:
- **A100 40GB**: $2-3/hour
- **A100 80GB**: $3-4/hour
- **H100 80GB**: $5-8/hour

**Full HumanEval experiment** (164 examples):
- With Llama-3.1-8B on A100: ~1 hour = **$2-3**
- With Llama-2-13B on A100: ~2 hours = **$4-6**
- With Llama-3.1-8B on H100: ~0.5 hours = **$2.50-4**

Very affordable for research!

---

## Quick Commands Summary

```bash
# 1. Get GPU node
srun --gres=gpu:a100:1 --mem=32G --time=4:00:00 --pty bash

# 2. Setup (one time)
module load cuda python
pip install torch transformers peft accelerate datasets

# 3. Run experiment
python experiments/compare_baseline_vs_adaptive.py --dataset humaneval --limit 164

# 4. Monitor
watch nvidia-smi
```

---

## Best Practice Workflow

1. **Start small**: Test with 1B model on 10 examples (5 min, free)
2. **Verify setup**: Ensure code runs and LoRAs are created
3. **Scale to 7-8B**: Run on 50 examples (20 min, $1)
4. **Full evaluation**: Run on full dataset (1-2 hours, $3-6)

This way you catch bugs early without wasting GPU time!
