"""
Compare base model (no adaptation) vs continual learning system.

This answers: Does continual learning with LoRA retrieval improve performance?
"""

import sys
sys.path.append('..')

from lora_retriever import LoRARetriever, LoRARetrieverConfig
from data_loaders import DatasetLoader
import json


def run_comparison(dataset_name: str = "humaneval", limit: int = 50):
    """
    Run baseline vs adaptive comparison.

    Args:
        dataset_name: "humaneval", "gsm8k", "squad", or "arc"
        limit: Number of test examples
    """
    print("="*70)
    print("BASELINE vs CONTINUAL LEARNING COMPARISON")
    print("="*70)
    print(f"\nDataset: {dataset_name}")
    print(f"Examples: {limit}\n")

    # Load dataset
    print("Loading dataset...")
    if dataset_name == "humaneval":
        tasks = DatasetLoader.load_humaneval(limit=limit)
    elif dataset_name == "gsm8k":
        tasks = DatasetLoader.load_gsm8k(limit=limit)
    elif dataset_name == "squad":
        tasks = DatasetLoader.load_squad(limit=limit)
    elif dataset_name == "arc":
        tasks = DatasetLoader.load_arc(limit=limit)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    print(f"Loaded {len(tasks)} tasks\n")

    # Setup: Baseline (no adaptation)
    print("Setting up BASELINE (base model, no LoRA adaptation)...")
    config_baseline = LoRARetrieverConfig(
        base_model="meta-llama/Llama-3.2-1B",
        similarity_threshold=999.0,  # Never match = always base model
        lora_storage_dir="./loras_baseline"
    )
    baseline = LoRARetriever(config_baseline)
    print("✓ Baseline ready\n")

    # Setup: Adaptive (continual learning)
    print("Setting up ADAPTIVE (continual learning with LoRA retrieval)...")
    config_adaptive = LoRARetrieverConfig(
        base_model="meta-llama/Llama-3.2-1B",
        similarity_threshold=0.7,  # Normal operation
        lora_rank=8,
        replay_buffer_size=20,
        lora_storage_dir="./loras_adaptive"
    )
    adaptive = LoRARetriever(config_adaptive)
    print("✓ Adaptive ready\n")

    # Run experiments
    print("="*70)
    print("RUNNING EXPERIMENTS")
    print("="*70)

    baseline_results = []
    adaptive_results = []

    # Track learning curve for adaptive (every 10 tasks)
    adaptive_curve = []

    for i, task in enumerate(tasks):
        print(f"\n[{i+1}/{len(tasks)}] Processing task...")

        # Baseline
        print("  → Baseline...")
        r1, s1 = baseline.process(task['task'], validator_fn=task['validator'])
        baseline_results.append(s1)

        # Adaptive
        print("  → Adaptive...")
        r2, s2 = adaptive.process(task['task'], validator_fn=task['validator'])
        adaptive_results.append(s2)

        # Track curve
        if (i+1) % 10 == 0 or i == len(tasks) - 1:
            recent_adaptive = sum(adaptive_results[-10:]) / min(10, len(adaptive_results))
            adaptive_curve.append({
                'task_num': i+1,
                'success_rate': recent_adaptive
            })
            print(f"  📊 Adaptive last 10: {recent_adaptive:.1%}")

    # Results
    print("\n" + "="*70)
    print("RESULTS")
    print("="*70)

    baseline_success_rate = sum(baseline_results) / len(baseline_results)
    adaptive_success_rate = sum(adaptive_results) / len(adaptive_results)

    print(f"\nBaseline (no adaptation):")
    print(f"  Success: {sum(baseline_results)}/{len(baseline_results)}")
    print(f"  Rate: {baseline_success_rate:.1%}")

    print(f"\nAdaptive (continual learning):")
    print(f"  Success: {sum(adaptive_results)}/{len(adaptive_results)}")
    print(f"  Rate: {adaptive_success_rate:.1%}")
    print(f"  LoRAs created: {adaptive.lora_manager.get_statistics()['total_loras']}")

    improvement = adaptive_success_rate - baseline_success_rate
    print(f"\nImprovement: {improvement:+.1%}")

    if improvement > 0:
        print("✓ Continual learning IMPROVED performance")
    elif improvement < 0:
        print("✗ Continual learning HURT performance (unusual)")
    else:
        print("= No difference")

    # Learning curve
    print(f"\nLearning Curve (Adaptive):")
    for point in adaptive_curve:
        print(f"  Tasks 1-{point['task_num']}: {point['success_rate']:.1%}")

    # Save results
    results = {
        'dataset': dataset_name,
        'num_tasks': len(tasks),
        'baseline': {
            'success_rate': baseline_success_rate,
            'successes': sum(baseline_results),
            'results': baseline_results
        },
        'adaptive': {
            'success_rate': adaptive_success_rate,
            'successes': sum(adaptive_results),
            'results': adaptive_results,
            'loras_created': adaptive.lora_manager.get_statistics()['total_loras'],
            'learning_curve': adaptive_curve
        },
        'improvement': improvement
    }

    with open(f'results_{dataset_name}_{limit}.json', 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n✓ Results saved to results_{dataset_name}_{limit}.json")
    print("="*70)

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compare baseline vs continual learning")
    parser.add_argument("--dataset", default="humaneval",
                       choices=["humaneval", "gsm8k", "squad", "arc"],
                       help="Dataset to use")
    parser.add_argument("--limit", type=int, default=50,
                       help="Number of examples to test")

    args = parser.parse_args()

    run_comparison(args.dataset, args.limit)
