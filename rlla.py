"""Adapters for the pinned ToolRL dataset and its unmodified reward functions."""

from contextlib import redirect_stdout
from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
import os
import random

from datasets import Dataset


def load_split(root, split):
    path = root / "dataset/rlla_4k" / f"{split}.parquet"
    return Dataset.from_parquet(str(path), columns=["prompt", "reward_model"])


def prompt_stream(dataset, count, seed=42):
    # Build the prompt order before grouping so all batch sizes cross epoch boundaries identically.
    order = []
    rng = random.Random(seed)
    while len(order) < count:
        order.extend(rng.sample(range(len(dataset)), len(dataset)))
    return dataset.select(order[:count])


def reward_functions(root):
    # Only these five upstream flags are read by the two scorers we actually call.
    overrides = ("REFINEDREWARD", "MAX1STEP30MAX3", "SCHEDULEREWARD", "COARSEREWARD", "INTERMEDIATEREWARD")
    active = [name for name in overrides if os.getenv(name) == "1"]
    if active:
        raise ValueError(f"Unset active ToolRL reward overrides before training: {', '.join(active)}")
    source = root / "verl/utils/reward_score/rlla.py"
    spec = spec_from_file_location("toolrl_rlla", source)
    scorer = module_from_spec(spec)
    spec.loader.exec_module(scorer)

    def score(completions, reward_model, *, fn, low, high, **kwargs):
        answers = [r["ground_truth"] for r in reward_model]
        texts = [[{"content": c[0]["content"].strip()}] for c in completions]
        # Upstream prints every response and reference. Scores do not depend on that output.
        with open(os.devnull, "w") as sink, redirect_stdout(sink):
            return fn(texts, answers, 0, high, low)

    accuracy = partial(score, fn=scorer.customize_correctness_reward_tool, low=-3., high=3.)
    accuracy.__name__ = "accuracy_reward"
    formatting = partial(score, fn=scorer.customize_format_reward_func, low=0., high=1.)
    formatting.__name__ = "format_pass"
    return [accuracy, formatting]
