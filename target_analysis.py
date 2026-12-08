"""Separate top-16 teacher normalization and cutoff using saved gradient-probe shards."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from trainer import exact_target, pooled_target


def target_distances(candidates, weight):
    """Total variation is the fraction of probability moved between vocabulary IDs."""
    ids, a = exact_target(candidates, weight)
    shifted = [(scores + math.log(w), tokens)
               for (scores, tokens), w in zip(candidates, (weight, 1 - weight), strict=True)]
    logits = torch.cat([scores for scores, _ in shifted], dim=-1)
    b = logits.softmax(-1)
    c_ids, c = pooled_target(shifted)
    # Use at most 32 columns per position, combining both teachers' entries for the same ID.
    sorted_ids = ids.sort(dim=-1).values
    slots = torch.searchsorted(sorted_ids, ids.contiguous())
    c_slots = torch.searchsorted(sorted_ids, c_ids.contiguous())
    a_vocab = torch.zeros_like(a).scatter_add_(-1, slots, a)
    b_vocab = torch.zeros_like(b).scatter_add_(-1, slots, b)
    c_vocab = torch.zeros_like(a).scatter_add_(-1, c_slots, c)
    top = logits.topk(17).values
    kept = (top[..., :16].logsumexp(-1) - logits.logsumexp(-1)).exp()
    return {
        "normalization_tv": (a_vocab - b_vocab).abs().sum(-1) / 2,
        "cutoff_tv": (b_vocab - c_vocab).abs().sum(-1) / 2,
        "total_tv": (a_vocab - c_vocab).abs().sum(-1) / 2,
        "discarded_entry_mass": (1 - kept).clamp(0, 1),
        "cutoff_boundary_tie": (top[..., 15] == top[..., 16]).float(),
    }


def read_shards(directory, config):
    rows = []
    for i, index in enumerate(config["indices"]):
        path = directory / f"prompt-{i:04}.pt"
        shard = torch.load(path, map_location="cpu", weights_only=True)
        if shard["index"] != index or len(shard["answers"]) != config["group_size"]:
            raise ValueError(f"Prompt group does not match protocol: {path}")
        for j, answer in enumerate(shard["answers"]):
            candidates = answer["candidates"]
            n = answer["tokens"].numel()
            if (len(candidates) != 2 or not n or any(
                    scores.shape != (1, n, 16) or ids.shape != scores.shape or not scores.isfinite().all()
                    for scores, ids in candidates)):
                raise ValueError(f"Invalid saved candidates: {path}, answer {j}")
            for w in config["accuracy_weights"]:
                metrics = target_distances(candidates, w)
                rows.append(dict(prompt=index, answer=j, tokens=n, accuracy_weight=w,
                                 **{k: v.double().mean().item() for k, v in metrics.items()}))
    return rows


def summarize(rows, weights):
    summaries = []
    for weight in weights:
        subset = [r for r in rows if r["accuracy_weight"] == weight]
        tokens = np.array([r["tokens"] for r in subset])
        indices, group = np.unique([r["prompt"] for r in subset], return_inverse=True)
        row = dict(accuracy_weight=weight, prompts=len(indices), answers=len(subset), tokens=int(tokens.sum()))
        for key in ("normalization_tv", "cutoff_tv", "total_tv", "discarded_entry_mass", "cutoff_boundary_tie"):
            row[key] = np.average([r[key] for r in subset], weights=tokens)
        # Resample entire prompts, keeping all eight correlated answers and both mechanisms paired.
        delta = np.array([r["cutoff_tv"] - r["normalization_tv"] for r in subset])
        sums = np.bincount(group, weights=delta*tokens)
        counts = np.bincount(group, weights=tokens)
        rng = np.random.default_rng(104729)
        draws = rng.integers(0, len(indices), size=(2000, len(indices)))
        boot = sums[draws].sum(1) / counts[draws].sum(1)
        row["cutoff_minus_normalization_tv"] = sums.sum() / counts.sum()
        row["ci95_low"], row["ci95_high"] = np.quantile(boot, [0.025, 0.975])
        summaries.append(row)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="the previous followup/gradient directory")
    args = parser.parse_args()
    config = json.loads((args.directory / "protocol.json").read_text())
    if config["protocol"] != 1 or len(set(config["indices"])) != config["prompts"] or len(config["indices"]) != config["prompts"]:
        parser.error("unexpected gradient-probe protocol or prompt count")
    missing = [i for i in range(config["prompts"]) if not (args.directory / f"prompt-{i:04}.pt").is_file()]
    if missing:
        parser.error(f"missing {len(missing)} saved prompt groups in {args.directory}; run on the pod with the original .pt files")
    torch.set_num_threads(1)
    rows = read_shards(args.directory, config)
    summary = summarize(rows, config["accuracy_weights"])
    out = args.directory / "target-analysis"
    out.mkdir(exist_ok=True)
    for name, data in (("summary.csv", summary), ("per-answer.csv", rows)):
        temp = out / (name + ".tmp")
        with temp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
        temp.replace(out / name)
    for r in summary:
        print(f"{r['accuracy_weight']:.0%} accuracy teacher: probability moved by normalization "
              f"{r['normalization_tv']:.2%}, by cutoff {r['cutoff_tv']:.2%}, "
              f"paired difference {100*r['cutoff_minus_normalization_tv']:+.2f} pp "
              f"(95% prompt bootstrap {100*r['ci95_low']:+.2f} to {100*r['ci95_high']:+.2f} pp)")
    print(f"Saved {out / 'summary.csv'}")
    from tracking import enabled, start_run
    if enabled():
        import wandb
        with start_run(out, "Teacher targets | normalization vs cutoff", args.directory.resolve().parents[1].name,
                       "target-analysis", config) as run:
            columns = list(summary[0])
            run.log({"targets/summary": wandb.Table(columns=columns, data=[[r[c] for c in columns] for r in summary])})
            artifact = wandb.Artifact(f"target-analysis-{run.id}", type="evaluation")
            for name in ("summary.csv", "per-answer.csv"):
                artifact.add_file(str(out / name))
            run.log_artifact(artifact)


if __name__ == "__main__":
    main()
