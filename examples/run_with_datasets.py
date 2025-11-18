"""Example: Running LoRA Retriever with real datasets."""

import sys
sys.path.append('..')

from lora_retriever import LoRARetriever, LoRARetrieverConfig
from data_loaders import DatasetLoader
import random


def run_continual_learning_experiment():
    """
    Run continual learning experiment with mixed dataset.

    This demonstrates:
    1. Different task types → different LoRAs created
    2. Similar tasks → LoRA reuse and refinement
    3. Success/failure tracking
    """

    print("="*70)
    print("CONTINUAL LEARNING EXPERIMENT")
    print("="*70)

    # Configure system
    config = LoRARetrieverConfig(
        base_model="meta-llama/Llama-3.2-1B",  # Small model for testing
        lora_rank=8,
        similarity_threshold=0.7,
        replay_buffer_size=20,
        max_training_steps=30,  # Keep training fast
        min_training_steps=5,
        learning_rate=2e-4,
        negative_weight=-0.5
    )

    # Initialize system
    retriever = LoRARetriever(config)

    # Load mixed dataset
    print("\nLoading datasets...")
    examples = DatasetLoader.create_mixed_dataset(samples_per_type=20)

    # Shuffle to mix task types (more realistic)
    random.shuffle(examples)

    print(f"\nProcessing {len(examples)} tasks in continual learning mode...")
    print("Each task will immediately update/create a LoRA\n")

    # Track results by category
    results_by_category = {}

    # Process each task
    for i, example in enumerate(examples):
        print(f"\n{'='*70}")
        print(f"Task {i+1}/{len(examples)} [{example['category']}]")
        print(f"{'='*70}")

        # Process with custom validator
        response, success = retriever.process(
            example['task'],
            validator_fn=example['validator']
        )

        # Track by category
        cat = example['category']
        if cat not in results_by_category:
            results_by_category[cat] = {'success': 0, 'total': 0}
        results_by_category[cat]['total'] += 1
        if success:
            results_by_category[cat]['success'] += 1

        # Print snippet of response
        print(f"\nResponse: {response[:150]}...")
        print(f"Ground truth: {example['ground_truth'][:150]}...")

        # Periodic progress report
        if (i + 1) % 10 == 0:
            print(f"\n{'─'*70}")
            print(f"PROGRESS REPORT ({i+1} tasks completed)")
            print(f"{'─'*70}")
            stats = retriever.get_statistics()
            print(f"LoRAs created: {stats['loras']['total_loras']}")
            print(f"Overall success rate: {stats['interactions']['success_rate']:.1%}")

            print("\nSuccess by category:")
            for cat, res in results_by_category.items():
                rate = res['success'] / res['total'] if res['total'] > 0 else 0
                print(f"  {cat}: {rate:.1%} ({res['success']}/{res['total']})")
            print(f"{'─'*70}\n")

    # Final report
    print("\n" + "="*70)
    print("FINAL RESULTS")
    print("="*70)

    final_stats = retriever.get_statistics()
    print(f"\nSystem Statistics:")
    print(f"  Total LoRAs: {final_stats['loras']['total_loras']}")
    print(f"  Total interactions: {final_stats['interactions']['total_interactions']}")
    print(f"  Overall success rate: {final_stats['interactions']['success_rate']:.1%}")

    print(f"\nSuccess by Category:")
    for cat, res in results_by_category.items():
        rate = res['success'] / res['total'] if res['total'] > 0 else 0
        print(f"  {cat}: {rate:.1%} ({res['success']}/{res['total']})")

    # Analyze LoRA usage
    print(f"\nLoRA Analysis:")
    lora_stats = final_stats['loras']
    if lora_stats['total_loras'] > 0:
        print(f"  Most used LoRA: {lora_stats['most_used']}")
        print(f"  Best performer: {lora_stats['best_performer']}")
        print(f"  Avg LoRA success rate: {lora_stats['avg_success_rate']:.1%}")

    # Show which LoRAs were created for which categories
    print(f"\nLoRA Specialization:")
    all_loras = retriever.lora_manager.get_all_loras()
    for lora in all_loras:
        interactions = retriever.store.get_interactions_by_lora(lora.lora_id)
        if interactions:
            categories = [i.get('metadata', {}).get('category', 'unknown') for i in interactions]
            most_common = max(set(categories), key=categories.count) if categories else 'unknown'
            print(f"  {lora.lora_id}: {most_common} ({lora.usage_count} uses, {lora.success_rate:.1%} success)")

    print("\n" + "="*70)


def run_single_dataset_experiment(dataset_name: str = "gsm8k", limit: int = 50):
    """
    Run experiment on a single dataset type.

    Args:
        dataset_name: "gsm8k", "humaneval", "squad", "arc"
        limit: Number of examples
    """
    print(f"Running {dataset_name} experiment ({limit} examples)...\n")

    config = LoRARetrieverConfig(
        base_model="meta-llama/Llama-3.2-1B",
        lora_rank=8,
        similarity_threshold=0.75,  # Higher for similar tasks
    )

    retriever = LoRARetriever(config)

    # Load dataset
    if dataset_name == "gsm8k":
        examples = DatasetLoader.load_gsm8k(limit=limit)
    elif dataset_name == "humaneval":
        examples = DatasetLoader.load_humaneval(limit=limit)
    elif dataset_name == "squad":
        examples = DatasetLoader.load_squad(limit=limit)
    elif dataset_name == "arc":
        examples = DatasetLoader.load_arc(limit=limit)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    # Process
    successes = 0
    for i, example in enumerate(examples):
        print(f"[{i+1}/{len(examples)}] Processing...")
        response, success = retriever.process(
            example['task'],
            validator_fn=example['validator']
        )
        if success:
            successes += 1

    # Report
    print(f"\n{'='*70}")
    print(f"Results: {successes}/{len(examples)} ({successes/len(examples):.1%})")
    stats = retriever.get_statistics()
    print(f"LoRAs created: {stats['loras']['total_loras']}")
    print(f"{'='*70}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["mixed", "single"], default="mixed")
    parser.add_argument("--dataset", default="gsm8k", help="For single mode")
    parser.add_argument("--limit", type=int, default=50, help="Number of examples")
    args = parser.parse_args()

    if args.mode == "mixed":
        run_continual_learning_experiment()
    else:
        run_single_dataset_experiment(args.dataset, args.limit)
