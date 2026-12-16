"""MBPP task loading, prompts and evaluation using the dataset's own tests."""

import subprocess
import sys
import tempfile

from datasets import load_dataset

from .config import PASS_CODE, TASK_SAMPLE_SEED, TIMEOUT_SECONDS


def load_tasks(n, seed=TASK_SAMPLE_SEED):
    """Reproducible random sample of n tasks from MBPP's hand-verified test split."""
    tasks = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    sampled = tasks.sort("task_id").shuffle(seed=seed).select(range(n))
    return list(sampled.sort("task_id"))


def build_prompt(task):
    """Prompt format from the MBPP README, without the few-shot examples."""
    tests = "\n".join(task["test_list"])
    return (
        f"You are an expert Python programmer, and here is your task: {task['prompt']} "
        f"Your code should pass these tests:\n\n{tests}\n"
    )


def run_tests(code, task):
    """Run MBPP's own tests against code. Returns (passed, error)."""
    script = "\n".join([
        '__name__ = "solution"',
        *task["test_imports"],
        code,
        *task["test_list"],
        f"import os; os._exit({PASS_CODE})",
    ])
    with tempfile.TemporaryDirectory() as tmp:
        try:
            result = subprocess.run(
                [sys.executable, "-I", "-c", script],
                cwd=tmp,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                timeout=TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
    if result.returncode == PASS_CODE:
        return True, ""
    lines = result.stderr.strip().splitlines()
    return False, lines[-1] if lines else f"exit code {result.returncode}"
