"""Task execution, experiment metadata and per-task JSONL checkpoints."""

import json
import re
import sys
import time
from datetime import datetime, timezone

import datasets
import pandas as pd
import torch
import transformers
from transformers import set_seed

from .config import MAX_NEW_TOKENS, TASK_SAMPLE_SEED, TEMPERATURE, TIMEOUT_SECONDS
from .mbpp import run_tests
from .setups import setup_a, setup_b, setup_c

SETUPS = {"A": setup_a, "B": setup_b, "C": setup_c}


def classify_error(passed, error):
    """Categorize a test outcome into Pass or a concise error class."""
    if passed:
        return "Pass"
    if not error:
        return "UnknownError"
    text = str(error).strip()
    if text.lower() == "timeout":
        return "Timeout"
    if text.lower().startswith("exit code"):
        return "ExitError"
    head = text.split(":", 1)[0].strip()
    if re.fullmatch(r"[A-Za-z_]\w*", head):
        return head
    return "Other"


def run_setup(setup_name, tasks, coder, planner, *, seed=0, log_path=None):
    """Run setup A, B or C and optionally save each completed task to JSONL."""
    setup = SETUPS[setup_name]
    rows = {}
    if log_path is not None and log_path.exists():
        _, previous = read_log(log_path)
        rows = {row["task_id"]: row for row in previous
                if row["setup"] == setup_name and row["seed"] == seed}

    for task in tasks:
        if task["task_id"] in rows:
            continue
        set_seed(seed)
        start = time.perf_counter()
        result = setup(task, coder, planner)
        passed, error = run_tests(result["code"], task)

        calls = result["calls"]
        planner_calls = [call for call in calls if call.get("role") == "planner"]
        coder_calls = [call for call in calls if call.get("role") == "coder"]
        row = {
            "setup": setup_name,
            "task_id": task["task_id"],
            "seed": seed,
            "passed": passed,
            "error": error,
            "error_type": classify_error(passed, error),
            "num_calls": len(calls),
            "input_tokens": sum(call["input_tokens"] for call in calls),
            "output_tokens": sum(call["output_tokens"] for call in calls),
            "tokens": sum(call["tokens"] for call in calls),
            "planner_tokens": sum(call["tokens"] for call in planner_calls),
            "coder_tokens": sum(call["tokens"] for call in coder_calls),
            "runtime_seconds": time.perf_counter() - start,
            "plan": result["plan"],
            "code": result["code"],
        }
        if log_path is not None:
            with open(log_path, "a", encoding="utf-8") as log:
                log.write(json.dumps({"type": "result", **row, "calls": calls}) + "\n")
        rows[task["task_id"]] = row
        status = "PASS" if passed else f"FAIL ({row['error_type']}: {error})"
        print(f"{setup_name} task {row['task_id']}: {status} "
              f"[{row['tokens']} tok, {row['runtime_seconds']:.2f}s]", flush=True)
    return pd.DataFrame([
        {key: value for key, value in rows[task["task_id"]].items() if key != "calls"}
        for task in tasks
    ])


def read_log(log_path):
    """Read the run header and original task records, including model calls."""
    with open(log_path, encoding="utf-8") as log:
        metadata = json.loads(next(log))
        records = [json.loads(line) for line in log if line.strip()]
    if metadata["type"] != "metadata":
        records.insert(0, metadata)
        metadata = {}
    return metadata, [
        {key: value for key, value in row.items() if key != "type"}
        for row in records if row["type"] == "result"
    ]


def start_log(tasks, coder, planner, log_path, *, seeds):
    """Record settings for a new run, or verify a resumed run uses the same settings."""
    metadata = {
        "type": "metadata",
        "model": coder.name,
        "planner_model": planner.name,
        "gpu": torch.cuda.get_device_name(0),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "datasets": datasets.__version__, "python": sys.version},
        "dataset": "google-research-datasets/mbpp",
        "dataset_config": "sanitized",
        "split": "test",
        "task_sample_seed": TASK_SAMPLE_SEED,
        "task_ids": [task["task_id"] for task in tasks],
        "seeds": seeds,
        "max_new_tokens_per_call": MAX_NEW_TOKENS,
        "temperature": TEMPERATURE,
        "test_timeout_seconds": TIMEOUT_SECONDS,
        "setup_a": "Solo coder sees the task and tests and codes directly",
        "setup_b": "Solo coder sees the task and tests, plans, and codes in one conversation",
        "setup_c": "Planner agent sees the task and tests; coder agent receives only the plan",
    }
    if log_path.exists():
        saved, _ = read_log(log_path)
        if any(saved.get(key) != value for key, value in metadata.items()):
            raise ValueError("Saved run settings differ. Use the original environment or start a new run.")
        return
    metadata["started_at"] = datetime.now(timezone.utc).isoformat()
    with log_path.open("x", encoding="utf-8") as log:
        log.write(json.dumps(metadata) + "\n")
