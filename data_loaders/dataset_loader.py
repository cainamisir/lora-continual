"""Dataset loaders for continual learning evaluation."""

from datasets import load_dataset
from typing import List, Dict, Tuple, Callable, Optional
import re


class DatasetLoader:
    """Load and format datasets for LoRA retrieval system."""

    @staticmethod
    def load_gsm8k(split: str = "train", limit: Optional[int] = None) -> List[Dict]:
        """
        Load GSM8K math word problems.

        Returns:
            List of dicts with 'task', 'ground_truth', 'validator'
        """
        ds = load_dataset("gsm8k", "main", split=split)
        if limit:
            ds = ds.select(range(min(limit, len(ds))))

        def extract_answer(text: str) -> str:
            """Extract final numerical answer."""
            # GSM8K format: "#### 42"
            match = re.search(r'####\s*(-?\d+(?:,\d+)*(?:\.\d+)?)', text)
            if match:
                return match.group(1).replace(',', '')
            return text

        def validator(task: str, response: str, ground_truth: str) -> Tuple[bool, Optional[str]]:
            """Check if response contains correct answer."""
            gt_answer = extract_answer(ground_truth)
            # Look for the number in response
            response_numbers = re.findall(r'-?\d+(?:,\d+)*(?:\.\d+)?', response)
            if response_numbers:
                # Check last number (usually the final answer)
                final_answer = response_numbers[-1].replace(',', '')
                if final_answer == gt_answer:
                    return True, None
            return False, f"Expected {gt_answer}, got {response_numbers[-1] if response_numbers else 'no answer'}"

        examples = []
        for item in ds:
            examples.append({
                'task': item['question'],
                'ground_truth': item['answer'],
                'validator': lambda t, r, gt=item['answer']: validator(t, r, gt),
                'category': 'math'
            })

        return examples

    @staticmethod
    def load_humaneval(limit: Optional[int] = None) -> List[Dict]:
        """
        Load HumanEval code generation problems.

        Returns:
            List of dicts with 'task', 'ground_truth', 'validator'
        """
        ds = load_dataset("openai_humaneval", split="test")
        if limit:
            ds = ds.select(range(min(limit, len(ds))))

        def validator(task: str, response: str, test_code: str, entry_point: str) -> Tuple[bool, Optional[str]]:
            """Check if generated code passes tests."""
            # Extract code from response
            code_match = re.search(r'```python\n(.*?)\n```', response, re.DOTALL)
            if code_match:
                code = code_match.group(1)
            else:
                code = response

            # Try to execute test (simplified - in practice use sandbox)
            try:
                exec_globals = {}
                exec(code, exec_globals)
                if entry_point not in exec_globals:
                    return False, f"Function {entry_point} not found"

                # Run test
                exec(test_code, exec_globals)
                return True, None
            except Exception as e:
                return False, f"Test failed: {str(e)}"

        examples = []
        for item in ds:
            prompt = item['prompt']
            task = f"Complete this Python function:\n\n{prompt}"

            examples.append({
                'task': task,
                'ground_truth': item['canonical_solution'],
                'validator': lambda t, r, test=item['test'], ep=item['entry_point']: validator(t, r, test, ep),
                'category': 'code'
            })

        return examples

    @staticmethod
    def load_squad(split: str = "validation", limit: Optional[int] = None) -> List[Dict]:
        """
        Load SQuAD v2 question answering.

        Returns:
            List of dicts with 'task', 'ground_truth', 'validator'
        """
        ds = load_dataset("squad_v2", split=split)
        if limit:
            ds = ds.select(range(min(limit, len(ds))))

        def validator(task: str, response: str, answers: List[str]) -> Tuple[bool, Optional[str]]:
            """Check if response contains any correct answer."""
            response_lower = response.lower().strip()
            for answer in answers:
                if answer.lower().strip() in response_lower:
                    return True, None
            return False, f"Expected one of {answers}, got {response[:50]}..."

        examples = []
        for item in ds:
            # Skip unanswerable questions
            if not item['answers']['text']:
                continue

            task = f"Context: {item['context']}\n\nQuestion: {item['question']}\n\nAnswer:"

            examples.append({
                'task': task,
                'ground_truth': item['answers']['text'][0],  # First answer
                'validator': lambda t, r, ans=item['answers']['text']: validator(t, r, ans),
                'category': 'qa'
            })

        return examples

    @staticmethod
    def load_arc(difficulty: str = "Challenge", limit: Optional[int] = None) -> List[Dict]:
        """
        Load ARC (AI2 Reasoning Challenge).

        Args:
            difficulty: "Easy" or "Challenge"

        Returns:
            List of dicts with 'task', 'ground_truth', 'validator'
        """
        ds = load_dataset("ai2_arc", f"ARC-{difficulty}", split="test")
        if limit:
            ds = ds.select(range(min(limit, len(ds))))

        def validator(task: str, response: str, correct_answer: str, choices: Dict) -> Tuple[bool, Optional[str]]:
            """Check if response contains correct choice."""
            response_upper = response.upper()

            # Check if letter is in response
            if correct_answer in response_upper:
                return True, None

            # Check if answer text is in response
            correct_text = None
            for choice in choices['text']:
                if choices['label'][choices['text'].index(choice)] == correct_answer:
                    correct_text = choice
                    break

            if correct_text and correct_text.lower() in response.lower():
                return True, None

            return False, f"Expected {correct_answer} ({correct_text})"

        examples = []
        for item in ds:
            # Format as multiple choice
            choices_text = "\n".join([
                f"{label}. {text}"
                for label, text in zip(item['choices']['label'], item['choices']['text'])
            ])

            task = f"{item['question']}\n\n{choices_text}\n\nAnswer (letter only):"

            examples.append({
                'task': task,
                'ground_truth': item['answerKey'],
                'validator': lambda t, r, ans=item['answerKey'], ch=item['choices']: validator(t, r, ans, ch),
                'category': 'reasoning'
            })

        return examples

    @staticmethod
    def load_commonsense_qa(limit: Optional[int] = None) -> List[Dict]:
        """Load CommonsenseQA."""
        ds = load_dataset("commonsense_qa", split="validation")
        if limit:
            ds = ds.select(range(min(limit, len(ds))))

        def validator(task: str, response: str, correct_answer: str) -> Tuple[bool, Optional[str]]:
            response_upper = response.upper()
            if correct_answer in response_upper:
                return True, None
            return False, f"Expected {correct_answer}"

        examples = []
        for item in ds:
            choices_text = "\n".join([
                f"{label}. {text}"
                for label, text in zip(item['choices']['label'], item['choices']['text'])
            ])

            task = f"{item['question']}\n\n{choices_text}\n\nAnswer:"

            examples.append({
                'task': task,
                'ground_truth': item['answerKey'],
                'validator': lambda t, r, ans=item['answerKey']: validator(t, r, ans),
                'category': 'reasoning'
            })

        return examples

    @staticmethod
    def create_mixed_dataset(samples_per_type: int = 20) -> List[Dict]:
        """
        Create a mixed dataset with different task types.

        This is ideal for testing LoRA specialization.
        """
        print("Loading mixed dataset...")

        datasets = []

        try:
            print(f"  - Loading {samples_per_type} GSM8K math problems...")
            datasets.extend(DatasetLoader.load_gsm8k(limit=samples_per_type))
        except Exception as e:
            print(f"    Failed: {e}")

        try:
            print(f"  - Loading {samples_per_type} HumanEval code problems...")
            datasets.extend(DatasetLoader.load_humaneval(limit=samples_per_type))
        except Exception as e:
            print(f"    Failed: {e}")

        try:
            print(f"  - Loading {samples_per_type} SQuAD QA problems...")
            datasets.extend(DatasetLoader.load_squad(limit=samples_per_type))
        except Exception as e:
            print(f"    Failed: {e}")

        try:
            print(f"  - Loading {samples_per_type} ARC reasoning problems...")
            datasets.extend(DatasetLoader.load_arc(limit=samples_per_type))
        except Exception as e:
            print(f"    Failed: {e}")

        print(f"\nLoaded {len(datasets)} total examples")
        return datasets


def main():
    """Example usage."""
    # Load mixed dataset
    examples = DatasetLoader.create_mixed_dataset(samples_per_type=10)

    print(f"\nDataset statistics:")
    categories = {}
    for ex in examples:
        cat = ex['category']
        categories[cat] = categories.get(cat, 0) + 1

    for cat, count in categories.items():
        print(f"  {cat}: {count} examples")

    # Show example
    print(f"\nExample task ({examples[0]['category']}):")
    print(examples[0]['task'][:200] + "...")


if __name__ == "__main__":
    main()
