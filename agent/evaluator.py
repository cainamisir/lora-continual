"""Task evaluation to determine success/failure."""

from typing import Tuple, Optional
import re


class TaskEvaluator:
    """Evaluates whether a task execution was successful."""

    def __init__(self, config):
        """
        Args:
            config: Configuration object
        """
        self.config = config

    def evaluate(
        self,
        task: str,
        response: str,
        execution_result: dict
    ) -> Tuple[bool, Optional[str]]:
        """
        Evaluate if the task was completed successfully.

        Args:
            task: Original task description
            response: Model's response
            execution_result: Result dict from AgentExecutor

        Returns:
            Tuple of (success: bool, failure_reason: Optional[str])
        """
        # Check for execution errors
        if execution_result.get("error"):
            return False, f"Execution error: {execution_result['error']}"

        if execution_result.get("timeout"):
            return False, "Execution timeout"

        # Check for empty response
        if not response or len(response.strip()) < 10:
            return False, "Empty or too short response"

        # Check for common failure indicators
        failure_patterns = [
            r"I cannot",
            r"I can't",
            r"I don't know",
            r"I am unable",
            r"Error:",
            r"Exception:",
            r"Failed to",
        ]

        for pattern in failure_patterns:
            if re.search(pattern, response, re.IGNORECASE):
                return False, f"Response contains failure indicator: {pattern}"

        # If we get here, assume success
        # In a real system, you might have:
        # - Ground truth to compare against
        # - Unit tests to run
        # - External validators
        # - User feedback
        return True, None

    def evaluate_with_ground_truth(
        self,
        task: str,
        response: str,
        ground_truth: str
    ) -> Tuple[bool, Optional[str]]:
        """
        Evaluate against ground truth.

        Args:
            task: Task description
            response: Model's response
            ground_truth: Expected correct response

        Returns:
            Tuple of (success, failure_reason)
        """
        # Simple exact match (you'd want something more sophisticated)
        response_clean = response.strip().lower()
        ground_truth_clean = ground_truth.strip().lower()

        if response_clean == ground_truth_clean:
            return True, None

        # Check for substring match
        if ground_truth_clean in response_clean:
            return True, None

        return False, "Response does not match ground truth"

    def evaluate_with_validator(
        self,
        task: str,
        response: str,
        validator_fn
    ) -> Tuple[bool, Optional[str]]:
        """
        Evaluate using a custom validator function.

        Args:
            task: Task description
            response: Model's response
            validator_fn: Function that takes (task, response) and returns (bool, Optional[str])

        Returns:
            Tuple of (success, failure_reason)
        """
        try:
            return validator_fn(task, response)
        except Exception as e:
            return False, f"Validator error: {str(e)}"

    def compute_metrics(
        self,
        interactions: list
    ) -> dict:
        """
        Compute aggregate metrics over interactions.

        Args:
            interactions: List of interaction records

        Returns:
            Dict of metrics
        """
        if not interactions:
            return {
                "total": 0,
                "success_count": 0,
                "failure_count": 0,
                "success_rate": 0.0
            }

        total = len(interactions)
        success_count = sum(1 for i in interactions if i.get("success", False))
        failure_count = total - success_count

        return {
            "total": total,
            "success_count": success_count,
            "failure_count": failure_count,
            "success_rate": success_count / total if total > 0 else 0.0
        }
