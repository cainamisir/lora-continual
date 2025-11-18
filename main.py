"""Main orchestration for LoRA Retriever system."""

import numpy as np
from typing import Tuple, Optional, Dict
import uuid
from datetime import datetime

from config import LoRARetrieverConfig, InteractionRecord
from models import ModelLoader, LoRAManager
from retrieval import TaskEmbedder, LoRAMatcher
from training import ContinualLoRATrainer
from agent import AgentExecutor, TaskEvaluator
from storage import InteractionStore


class LoRARetriever:
    """Main system orchestrator for continual learning with LoRA retrieval."""

    def __init__(self, config: Optional[LoRARetrieverConfig] = None):
        """
        Initialize the LoRA Retriever system.

        Args:
            config: Configuration object (uses defaults if None)
        """
        self.config = config or LoRARetrieverConfig()
        self.interaction_count = 0

        print("Initializing LoRA Retriever...")

        # Initialize components
        print("- Loading model...")
        self.model_loader = ModelLoader(self.config)
        self.model_loader.load_base_model()

        print("- Setting up LoRA management...")
        self.lora_manager = LoRAManager(self.config)

        print("- Loading embedding model...")
        self.embedder = TaskEmbedder(self.config.embedding_model)

        print("- Initializing matcher...")
        self.matcher = LoRAMatcher(self.lora_manager, self.embedder, self.config)

        print("- Setting up trainer...")
        self.trainer = ContinualLoRATrainer(self.config, self.model_loader)

        print("- Initializing agent...")
        self.executor = AgentExecutor(self.model_loader, self.config)
        self.evaluator = TaskEvaluator(self.config)

        print("- Setting up storage...")
        self.store = InteractionStore(self.config.interactions_db)

        print("LoRA Retriever initialized successfully!\n")

    def process(
        self,
        task: str,
        validator_fn=None
    ) -> Tuple[str, bool]:
        """
        Process a task through the full continual learning loop.

        This is the main entry point for the system.

        Args:
            task: Task description
            validator_fn: Optional custom validator function

        Returns:
            Tuple of (response, success)
        """
        print(f"\n{'='*60}")
        print(f"Task: {task}")
        print(f"{'='*60}")

        # 1. RETRIEVE - Find best matching LoRA
        print("\n[1/5] Retrieving LoRA...")
        task_embedding = self.embedder.embed_task(task)
        lora_id, similarity = self.matcher.find_best_lora(task_embedding)

        if lora_id:
            print(f"  ✓ Found LoRA: {lora_id} (similarity: {similarity:.3f})")
        else:
            print(f"  → No matching LoRA (best: {similarity:.3f}, threshold: {self.config.similarity_threshold})")

        # 2. EXECUTE - Run task with model (+LoRA if found)
        print("\n[2/5] Executing task...")
        if lora_id:
            lora_metadata = self.lora_manager.get_lora(lora_id)
            model = self.model_loader.get_model_for_inference(lora_metadata.path)
        else:
            model = self.model_loader.get_model_for_inference()

        execution_result = self.executor.execute(task, model)
        response = execution_result["response"]
        print(f"  ✓ Execution complete ({execution_result['execution_time']:.2f}s)")

        # 3. EVALUATE - Determine success/failure
        print("\n[3/5] Evaluating result...")
        if validator_fn:
            success, failure_reason = self.evaluator.evaluate_with_validator(
                task, response, validator_fn
            )
        else:
            success, failure_reason = self.evaluator.evaluate(
                task, response, execution_result
            )

        status = "✓ SUCCESS" if success else "✗ FAILED"
        print(f"  {status}")
        if failure_reason:
            print(f"  Reason: {failure_reason}")

        # 4. TRAIN - Immediately update/create LoRA
        print("\n[4/5] Training LoRA...")
        interaction = {
            "task": task,
            "response": response,
            "success": success
        }

        if lora_id and similarity >= self.config.similarity_threshold:
            # Update existing LoRA
            print(f"  → Updating existing LoRA: {lora_id}")
            self._update_lora(lora_id, interaction, task_embedding, model)
        else:
            # Create new LoRA
            print(f"  → Creating new LoRA")
            lora_id = self._create_lora(interaction, task_embedding)

        # 5. STORE - Save interaction
        print("\n[5/5] Storing interaction...")
        self.store.save_interaction(
            task=task,
            response=response,
            success=success,
            lora_used=lora_id,
            failure_reason=failure_reason,
            execution_time=execution_result["execution_time"]
        )
        print("  ✓ Saved")

        # Maintenance
        self.interaction_count += 1
        if self.lora_manager.should_prune(self.interaction_count):
            print("\n[Maintenance] Pruning LoRAs...")
            removed = self.lora_manager.prune_loras()
            if removed:
                print(f"  Pruned {len(removed)} LoRAs")

        # Print stats
        self._print_stats()

        return response, success

    def _update_lora(
        self,
        lora_id: str,
        interaction: Dict,
        task_embedding: np.ndarray,
        current_model
    ):
        """Update an existing LoRA with new interaction."""
        lora_metadata = self.lora_manager.get_lora(lora_id)

        # Prepare training data (new + replay buffer)
        training_interactions = [interaction] + lora_metadata.replay_buffer

        # Train
        metrics = self.trainer.train_lora(
            current_model,
            training_interactions,
            lora_metadata.path
        )

        print(f"  ✓ Trained {metrics['steps']} steps (final loss: {metrics['final_loss']:.4f})")

        # Update metadata
        self.lora_manager.update_lora(lora_id, interaction, interaction["success"])
        self.lora_manager.update_centroid(lora_id, task_embedding)

    def _create_lora(
        self,
        interaction: Dict,
        task_embedding: np.ndarray
    ) -> str:
        """Create a new LoRA from scratch."""
        # Generate unique ID
        lora_id = f"lora_{uuid.uuid4().hex[:8]}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        # Create metadata
        lora_metadata = self.lora_manager.create_lora(lora_id, task_embedding)

        # Create and train new LoRA
        model_with_lora = self.model_loader.create_new_lora()

        metrics = self.trainer.train_lora(
            model_with_lora,
            [interaction],
            lora_metadata.path
        )

        print(f"  ✓ Created {lora_id}")
        print(f"  ✓ Trained {metrics['steps']} steps (final loss: {metrics['final_loss']:.4f})")

        # Update metadata
        self.lora_manager.update_lora(lora_id, interaction, interaction["success"])

        return lora_id

    def _print_stats(self):
        """Print current system statistics."""
        print(f"\n{'─'*60}")
        lora_stats = self.matcher.get_lora_statistics()
        interaction_stats = self.store.get_statistics()

        print("System Statistics:")
        print(f"  LoRAs: {lora_stats['total_loras']}")
        print(f"  Interactions: {interaction_stats['total_interactions']}")
        print(f"  Success rate: {interaction_stats['success_rate']:.1%}")
        if lora_stats['total_loras'] > 0:
            print(f"  Avg LoRA success: {lora_stats['avg_success_rate']:.1%}")
        print(f"{'─'*60}\n")

    def get_statistics(self) -> Dict:
        """Get comprehensive system statistics."""
        return {
            "loras": self.matcher.get_lora_statistics(),
            "interactions": self.store.get_statistics()
        }


def main():
    """Example usage."""
    # Initialize system
    config = LoRARetrieverConfig(
        base_model="meta-llama/Llama-3.2-1B",  # Or your preferred model
        lora_rank=8,
        similarity_threshold=0.7
    )

    retriever = LoRARetriever(config)

    # Example tasks
    tasks = [
        "Write a Python function to calculate fibonacci numbers",
        "Explain what a binary search tree is",
        "Write a function to sort a list using quicksort",
        "What is the time complexity of bubble sort?",
        "Implement a linked list in Python"
    ]

    print("Processing tasks...\n")
    for task in tasks:
        response, success = retriever.process(task)

        # Optional: print response
        # print(f"\nResponse: {response[:200]}...")

    # Final statistics
    print("\n" + "="*60)
    print("FINAL STATISTICS")
    print("="*60)
    stats = retriever.get_statistics()
    print(f"Total LoRAs created: {stats['loras']['total_loras']}")
    print(f"Total interactions: {stats['interactions']['total_interactions']}")
    print(f"Overall success rate: {stats['interactions']['success_rate']:.1%}")


if __name__ == "__main__":
    main()
