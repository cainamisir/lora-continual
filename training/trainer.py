"""Continual learning trainer with adaptive training steps."""

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import TrainingArguments, Trainer
from typing import List, Dict
import os


class InteractionDataset(Dataset):
    """Dataset of task interactions with weighting."""

    def __init__(self, examples: List[Dict], tokenizer, max_length: int = 512):
        """
        Args:
            examples: List of dicts with 'prompt', 'completion', 'weight'
            tokenizer: Tokenizer for the model
            max_length: Maximum sequence length
        """
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        example = self.examples[idx]

        # Format as instruction-response
        text = f"{example['prompt']}\n\n{example['completion']}"

        # Tokenize
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": encoding["input_ids"].squeeze(),  # For causal LM
            "weight": example.get("weight", 1.0)
        }


class WeightedTrainer(Trainer):
    """Custom trainer that supports per-example weighting."""

    def compute_loss(self, model, inputs, return_outputs=False):
        """Compute weighted loss."""
        weights = inputs.pop("weight", None)

        outputs = model(**inputs)
        loss = outputs.loss

        # Apply per-example weights if provided
        if weights is not None:
            weights = weights.to(loss.device)
            loss = loss * weights.mean()  # Weight the loss

        return (loss, outputs) if return_outputs else loss


class ContinualLoRATrainer:
    """Trainer for continual learning with LoRA adapters."""

    def __init__(self, config, model_loader):
        """
        Args:
            config: Configuration object
            model_loader: ModelLoader instance
        """
        self.config = config
        self.model_loader = model_loader

    def prepare_training_data(
        self,
        interactions: List[Dict]
    ) -> List[Dict]:
        """
        Convert interactions to training examples with weights.

        Args:
            interactions: List of interaction dicts with 'task', 'response', 'success'

        Returns:
            List of training examples with 'prompt', 'completion', 'weight'
        """
        training_examples = []

        for interaction in interactions:
            # Determine weight based on success
            if interaction["success"]:
                weight = 1.0
            else:
                weight = self.config.negative_weight if self.config.train_on_failures else 0.0

            if weight != 0.0:  # Skip if weight is 0
                training_examples.append({
                    "prompt": interaction["task"],
                    "completion": interaction["response"],
                    "weight": abs(weight)  # Use absolute value for loss scaling
                })

        return training_examples

    def train_lora(
        self,
        model,
        interactions: List[Dict],
        output_dir: str
    ) -> Dict[str, float]:
        """
        Train or continue training a LoRA adapter.

        Args:
            model: Model with LoRA adapter
            interactions: List of interaction records
            output_dir: Where to save the trained LoRA

        Returns:
            Training metrics dict
        """
        # Prepare data
        training_examples = self.prepare_training_data(interactions)

        if not training_examples:
            print("No training examples (all failures with weight=0)")
            return {"loss": 0.0, "steps": 0}

        dataset = InteractionDataset(
            training_examples,
            self.model_loader.tokenizer,
            max_length=512
        )

        # Training arguments with adaptive stopping
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=1,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate,
            logging_steps=1,
            save_strategy="no",  # We'll save manually
            fp16=True,
            report_to="none",
            disable_tqdm=True
        )

        # Create trainer
        trainer = WeightedTrainer(
            model=model,
            args=training_args,
            train_dataset=dataset
        )

        # Adaptive training loop
        print(f"Training on {len(training_examples)} examples...")
        metrics = self._adaptive_training(
            trainer,
            dataset,
            output_dir
        )

        return metrics

    def _adaptive_training(
        self,
        trainer: WeightedTrainer,
        dataset: Dataset,
        output_dir: str
    ) -> Dict[str, float]:
        """
        Train adaptively until loss converges.

        Args:
            trainer: Trainer instance
            dataset: Training dataset
            output_dir: Where to save

        Returns:
            Training metrics
        """
        model = trainer.model
        model.train()

        dataloader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=True
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.config.learning_rate
        )

        step = 0
        total_loss = 0.0
        prev_loss = float('inf')

        for epoch in range(self.config.max_training_steps):
            epoch_loss = 0.0

            for batch in dataloader:
                # Move to device
                batch = {k: v.to(model.device) for k, v in batch.items()}

                # Forward pass
                outputs = model(**{k: v for k, v in batch.items() if k != "weight"})
                loss = outputs.loss

                # Apply weight
                weight = batch.get("weight", torch.tensor(1.0)).to(loss.device)
                loss = loss * weight

                # Backward pass
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

                epoch_loss += loss.item()
                step += 1

            avg_loss = epoch_loss / len(dataloader)
            total_loss += avg_loss

            print(f"  Step {step}: loss={avg_loss:.4f}")

            # Check stopping criteria
            if step >= self.config.min_training_steps:
                # Stop if loss below threshold
                if avg_loss < self.config.loss_threshold:
                    print(f"  Loss converged below {self.config.loss_threshold}")
                    break

                # Stop if loss stopped improving
                if abs(prev_loss - avg_loss) < 0.001:
                    print(f"  Loss plateaued")
                    break

            prev_loss = avg_loss

            # Max steps reached
            if step >= self.config.max_training_steps:
                print(f"  Max steps ({self.config.max_training_steps}) reached")
                break

        # Save model
        self.model_loader.save_lora(model, output_dir)

        return {
            "loss": total_loss / step if step > 0 else 0.0,
            "final_loss": avg_loss,
            "steps": step
        }
