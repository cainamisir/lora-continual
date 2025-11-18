"""Model loading and LoRA management."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel, LoraConfig, get_peft_model, TaskType
from typing import Optional
import os


class ModelLoader:
    """Handles loading base model and applying LoRA adapters."""

    def __init__(self, config):
        self.config = config
        self.base_model = None
        self.tokenizer = None
        self.current_lora = None

    def load_base_model(self):
        """Load the base language model."""
        print(f"Loading base model: {self.config.base_model}")

        # Configure quantization if needed
        quantization_config = None
        if self.config.load_in_8bit:
            quantization_config = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_threshold=6.0
            )

        # Load model
        self.base_model = AutoModelForCausalLM.from_pretrained(
            self.config.base_model,
            quantization_config=quantization_config,
            device_map="auto",
            torch_dtype=torch.float16
        )

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.base_model)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print("Base model loaded successfully")
        return self.base_model, self.tokenizer

    def create_lora_config(self) -> LoraConfig:
        """Create LoRA configuration."""
        return LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.config.lora_rank,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            target_modules=self.config.target_modules,
            bias="none"
        )

    def create_new_lora(self) -> PeftModel:
        """Create a new LoRA adapter on the base model."""
        if self.base_model is None:
            self.load_base_model()

        lora_config = self.create_lora_config()
        model_with_lora = get_peft_model(self.base_model, lora_config)

        print(f"Created new LoRA (rank={self.config.lora_rank})")
        return model_with_lora

    def load_lora(self, lora_path: str) -> PeftModel:
        """Load an existing LoRA adapter."""
        if self.base_model is None:
            self.load_base_model()

        if not os.path.exists(lora_path):
            raise FileNotFoundError(f"LoRA not found: {lora_path}")

        model_with_lora = PeftModel.from_pretrained(
            self.base_model,
            lora_path,
            is_trainable=True  # Allow further training
        )

        print(f"Loaded LoRA from: {lora_path}")
        self.current_lora = lora_path
        return model_with_lora

    def save_lora(self, model: PeftModel, save_path: str):
        """Save LoRA adapter weights."""
        os.makedirs(save_path, exist_ok=True)
        model.save_pretrained(save_path)
        print(f"Saved LoRA to: {save_path}")

    def get_model_for_inference(self, lora_path: Optional[str] = None):
        """Get model ready for inference (with or without LoRA)."""
        if lora_path:
            model = self.load_lora(lora_path)
        else:
            if self.base_model is None:
                self.load_base_model()
            model = self.base_model

        model.eval()
        return model

    def generate(self, model, prompt: str, max_new_tokens: int = 512) -> str:
        """Generate text from the model."""
        inputs = self.tokenizer(prompt, return_tensors="pt", padding=True)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=self.tokenizer.pad_token_id
            )

        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Remove the prompt from response
        if response.startswith(prompt):
            response = response[len(prompt):].strip()

        return response
