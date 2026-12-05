"""Summarize the completed student grid."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from suite import CELLS, MATCHED_CELLS
from tracking import enabled, start_run
import wandb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--experiment", choices=("original", "matched"), default="original")
    args = parser.parse_args()
    root = args.output
    if args.experiment == "matched":
        matched_report(root)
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


def matched_report(root):
    rows = []
    for arm, (batch,) in MATCHED_CELLS.items():
        directory = root / f"{arm}-{batch}"
        row = json.loads((directory / "metrics.json").read_text())
        for bench in ("bfcl", "api-bank"):
            row.update(json.loads((directory / "benchmarks" / bench / "metrics.json").read_text()))
        rows.append(row)

    path = root / "matched-results.csv"
    columns = list(rows[0])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Comparison saved to {path}")
    for row in rows:
        print(f"{row['arm']}: RLLA {row['rlla_mean']:.3f}, BFCL {row['bfcl/ast']:.2f}%, "
              f"API-Bank exact {row['api-bank/exact_micro']:.2f}%")
    if enabled():
        directory = root / "matched-comparison"
        directory.mkdir(exist_ok=True)
        with start_run(directory, "matched-comparison", root.resolve().name, "report", {}) as run:
            table = wandb.Table(columns=columns, data=[[r[c] for c in columns] for r in rows])
            run.log({"comparison/results": table})
            artifact = wandb.Artifact(f"comparison-{run.id}", type="report")
            artifact.add_file(str(path))
            run.log_artifact(artifact)


if __name__ == "__main__":
    main()
