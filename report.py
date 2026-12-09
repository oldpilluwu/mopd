"""Summarize the completed student grid."""

import argparse
import csv
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from suite import CELLS, D_STYLE_CELLS, EXACT_ARM, FOLLOWUP_CELLS, MATCHED_CELLS, MATCHED_METHODS, STUDENT_TOPK_CELLS
from tracking import enabled, start_run
import wandb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--experiment", choices=("original", "matched", "followup", "d-style", "reverse-topk"), default="original")
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    root = args.output
    if args.experiment != "original":
        matched_report(root, args.seeds, experiment=args.experiment)
        return
    rows = [json.loads((root / f"{arm}-{batch}" / "metrics.json").read_text())
            for arm, sizes in CELLS.items() for batch in sizes]
    with (root / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for metric, label in [("accuracy_reward", "Tool-call accuracy reward"),
                          ("format_pass_rate", "Format pass rate")]:
        fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
        for arm, name in [("B", "One teacher"), ("C", "Both teachers")]:
            series = [row for row in rows if row["arm"] == arm]
            ax.plot([r["answers_per_update"] for r in series], [r[metric] for r in series],
                    marker="o", label=name)
        ax.set_xscale("log", base=2)
        ax.set_xticks(CELLS["B"], labels=CELLS["B"])
        ax.set(xlabel="Answers per optimizer update", ylabel=label)
        ax.legend()
        fig.savefig(root / f"{metric}.png", dpi=160)
        plt.close(fig)
    if enabled():
        with start_run(root, "suite-comparison", root.resolve().name, "report", {"student_runs": len(rows)}) as run:
            columns = list(rows[0])
            run.log({"comparison/results": wandb.Table(columns=columns, data=[[r[c] for c in columns] for r in rows]),
                     "comparison/accuracy_reward": wandb.Image(str(root / "accuracy_reward.png")),
                     "comparison/format_pass_rate": wandb.Image(str(root / "format_pass_rate.png"))})
            artifact = wandb.Artifact(f"comparison-{run.id}", type="report")
            artifact.add_file(str(root / "results.csv"))
            run.log_artifact(artifact)


def matched_rows(root, seed, cells):
    for arm, (batch,) in cells.items():
        directory = root / f"{arm}-{batch}"
        row = json.loads((directory / "metrics.json").read_text())
        for bench in ("bfcl", "api-bank"):
            row.update(json.loads((directory / "benchmarks" / bench / "metrics.json").read_text()))
        if seed is not None and row.get("seed") != seed:
            raise ValueError(f"Expected results for seed {seed} in {directory}")
        yield row


def write_table(path, rows):
    columns = list(rows[0])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Comparison saved to {path}")


def matched_report(root, seeds=None, experiment="matched"):
    followup = experiment == "followup"
    pair = {"d-style": D_STYLE_CELLS, "reverse-topk": STUDENT_TOPK_CELLS}.get(experiment, MATCHED_CELLS)
    cells = FOLLOWUP_CELLS if followup else pair
    rows = [row for seed in seeds or [None]
            for row in matched_rows(root if seed is None else root / f"seed-{seed}", seed, cells)]
    destination = root / "followup" if followup else root
    destination.mkdir(exist_ok=True)
    path = destination / "matched-results.csv"
    write_table(path, rows)
    summary = []
    if seeds:
        for metric in ("accuracy_reward", "format_pass_rate", "rlla_mean", "bfcl/ast", "api-bank/exact_micro",
                       "teacher_scored_tokens", "training_gpu_hours"):
            series = {MATCHED_METHODS[arm]: [r[metric] for r in rows if r["arm"] == arm] for arm in cells}
            pooled, routed = (series[MATCHED_METHODS[arm]] for arm in pair)
            contrast = "Routed minus mixture (paired)" if experiment == "reverse-topk" else "Routed minus pooled (paired)"
            series[contrast] = [b-a for a, b in zip(pooled, routed, strict=True)]
            if followup:
                exact = series[MATCHED_METHODS[EXACT_ARM]]
                series["Routed minus exact (paired)"] = [r-e for r, e in zip(routed, exact, strict=True)]
                series["Exact minus pooled (paired)"] = [e-p for e, p in zip(exact, pooled, strict=True)]
            for method, values in series.items():
                summary.append(dict(method=method, metric=metric, seeds=len(values), mean=mean(values),
                                    sample_sd=stdev(values) if len(values) > 1 else None))
        write_table(destination / "matched-summary.csv", summary)
    primary = None
    if followup and seeds and len(seeds) == 3:
        paired = next(r for r in summary if r["metric"] == "bfcl/ast" and r["method"] == "Routed minus exact (paired)")
        # Two-sided 90% Student t interval, three paired training seeds (df=2).
        half_width = 2.91998558 * paired["sample_sd"] / sqrt(3)
        low, high = paired["mean"] - half_width, paired["mean"] + half_width
        primary = dict(metric="bfcl/ast", contrast=paired["method"], mean_pp=paired["mean"],
                       ci90_low_pp=low, ci90_high_pp=high, equivalence_margin_pp=1.0,
                       inside_margin=low > -1.0 and high < 1.0)
        write_table(destination / "primary-bfcl.csv", [primary])
    for row in rows:
        name = row["arm"] if not seeds else f"{row['arm']} seed {row['seed']}"
        print(f"{name}: RLLA {row['rlla_mean']:.3f}, BFCL {row['bfcl/ast']:.2f}%, "
              f"API-Bank exact {row['api-bank/exact_micro']:.2f}%")
    if enabled():
        directory = destination / "matched-comparison"
        directory.mkdir(exist_ok=True)
        name = f"Matched tool calling | {len(seeds)} seeds | comparison" if seeds else "matched-comparison"
        if followup:
            name = "Teacher routing | three-way benchmark comparison"
        if experiment == "d-style":
            name = "D-style | one vs both teachers | paired comparison"
        if experiment == "reverse-topk":
            name = "Reverse KL | student top-16 | paired comparison"
        with start_run(directory, name, root.resolve().name, "report", {"seeds": seeds} if seeds else {}) as run:
            columns = list(rows[0])
            table = wandb.Table(columns=columns, data=[[r[c] for c in columns] for r in rows])
            run.log({"comparison/results": table})
            artifact = wandb.Artifact(f"comparison-{run.id}", type="report")
            artifact.add_file(str(path))
            if seeds:
                columns = list(summary[0])
                run.log({"comparison/seed_summary": wandb.Table(columns=columns, data=[
                    [row[c] for c in columns] for row in summary])})
                artifact.add_file(str(destination / "matched-summary.csv"))
            if primary:
                run.summary.update({f"primary/{k}": v for k, v in primary.items()})
                artifact.add_file(str(destination / "primary-bfcl.csv"))
            run.log_artifact(artifact)


if __name__ == "__main__":
    main()
