"""Shared W&B identity for training, evaluation, and suite reports."""

import json
import os
import uuid

import wandb


def enabled():
    return os.getenv("WANDB_MODE", "online").lower() != "disabled"


def start_run(directory, name, group, job_type, config):
    id_file = directory / "wandb-run-id.txt"
    if not id_file.exists():
        temp = id_file.with_suffix(".tmp")
        temp.write_text(uuid.uuid4().hex, encoding="ascii")
        temp.replace(id_file)
    return wandb.init(
        project=os.getenv("WANDB_PROJECT", "mopd"),
        group=os.getenv("WANDB_RUN_GROUP", group),
        job_type=job_type, name=name, config=config, dir=str(directory.resolve()),
        id=id_file.read_text(encoding="ascii").strip(),
        resume=None if os.getenv("WANDB_MODE") == "offline" else "allow",
    )


def log_results(run, output, metrics):
    summary = {f"eval/{key}": metrics[key] for key in
               ("accuracy_reward", "format_pass_rate", "held_out_prompts")}
    summary.update({f"cost/{key}": metrics[key] for key in ("teacher_scored_tokens", "training_gpu_hours")})
    if "rlla_mean" in metrics:
        summary["eval/rlla_mean"] = metrics["rlla_mean"]
    run.summary.update(summary)
    predictions = output / "eval_predictions.json"
    if predictions.exists():
        rows = json.loads(predictions.read_text(encoding="utf-8"))
        columns = list(rows[0])
        summary["eval/predictions"] = wandb.Table(columns=columns, data=[[r[c] for c in columns] for r in rows])
    run.log({**summary, "train/global_step": metrics["optimizer_steps"]})
    result = wandb.Artifact(f"results-{run.id}", type="evaluation")
    for name in ("run.json", "metrics.json"):
        result.add_file(str(output / name))
    run.log_artifact(result)
