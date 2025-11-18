"""Agent executor for running agentic tasks."""

from typing import Dict, Any, Optional
import time


class AgentExecutor:
    """Executes agentic tasks using the language model."""

    def __init__(self, model_loader, config):
        """
        Args:
            model_loader: ModelLoader instance
            config: Configuration object
        """
        self.model_loader = model_loader
        self.config = config

    def execute(
        self,
        task: str,
        model,
        max_steps: Optional[int] = None,
        timeout: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Execute an agentic task.

        Args:
            task: Task description
            model: Model to use (with or without LoRA)
            max_steps: Maximum number of agent steps
            timeout: Timeout in seconds

        Returns:
            Dict with 'response', 'steps_taken', 'execution_time'
        """
        max_steps = max_steps or self.config.max_agent_steps
        timeout = timeout or self.config.timeout_seconds

        start_time = time.time()
        steps_taken = 0
        response = ""

        try:
            # Simple execution: generate response
            # In a real agentic system, this would involve:
            # - Breaking down the task
            # - Taking actions
            # - Observing results
            # - Iterating

            prompt = self._format_task_prompt(task)
            response = self.model_loader.generate(
                model,
                prompt,
                max_new_tokens=512
            )
            steps_taken = 1

            execution_time = time.time() - start_time

            return {
                "response": response,
                "steps_taken": steps_taken,
                "execution_time": execution_time,
                "timeout": False,
                "error": None
            }

        except Exception as e:
            execution_time = time.time() - start_time
            return {
                "response": response,
                "steps_taken": steps_taken,
                "execution_time": execution_time,
                "timeout": execution_time >= timeout,
                "error": str(e)
            }

    def _format_task_prompt(self, task: str) -> str:
        """
        Format task into a prompt for the model.

        Args:
            task: Task description

        Returns:
            Formatted prompt
        """
        # Simple instruction format
        # You can customize this based on your model's preferred format
        return f"""Task: {task}

Please complete the task above. Provide a clear and concise response.

Response:"""

    def execute_with_retries(
        self,
        task: str,
        model,
        max_retries: int = 3
    ) -> Dict[str, Any]:
        """
        Execute task with retries on failure.

        Args:
            task: Task description
            model: Model to use
            max_retries: Maximum number of retries

        Returns:
            Execution result dict
        """
        for attempt in range(max_retries):
            result = self.execute(task, model)

            if not result["error"]:
                return result

            print(f"  Attempt {attempt + 1} failed: {result['error']}")

            if attempt < max_retries - 1:
                print("  Retrying...")

        return result
