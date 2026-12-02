"""Summarize the completed student grid."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from suite import CELLS
from tracking import enabled, start_run
import wandb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    root = parser.parse_args().output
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


if __name__ == "__main__":
    main()
