"""Launch one training job per cell, optionally preparing the two shared teachers."""

import argparse
from pathlib import Path
import subprocess
import sys


CELLS = {
    "A": (1024,),
    "B": (64, 256, 1024),
    "C": (64, 256, 1024),
    "D": (1024,),
    "E": (1024,),
}
MATCHED_CELLS = {"smopd": (1024,), "smopd-routed": (1024,)}
MATCHED_METHODS = {"smopd": "SMOPD pooled", "smopd-routed": "MOPD-style routed"}
STUDENT_CELLS = {**CELLS, **MATCHED_CELLS}
REVERSE_KL_ARMS = ("A", "E")
ADVANTAGE_CLIP = 5.0
TEACHERS = ("accuracy", "format")
TEACHER_REVISIONS = {
    "teacher-accuracy": "4e18d56f655693b1b0d99787f58f45b3b9538337",
    "teacher-format": "a3c31dc6332a563187a405a9f832e9195889452b",
}
ROOT = Path(__file__).resolve().parent


def matched_name(arm, batch, seed):
    return f"{MATCHED_METHODS[arm]} | {batch} answers | seed {seed}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("original", "matched"), default="original")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--only", help="one student cell, e.g. B-64")
    parser.add_argument("--gpus", type=int, default=8, help="GPUs on this node")
    parser.add_argument("--accuracy-teacher")
    parser.add_argument("--format-teacher")
    parser.add_argument("--published-teachers", action="store_true", help="reuse the two pinned oldpilluwu teachers")
    parser.add_argument("--seeds", type=int, nargs="+", help="paired training seeds for the matched experiment")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--toolrl", type=Path, default=Path(".cache/ToolRL"))
    parser.add_argument("--student", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--prompt-budget", type=int, default=19200)
    parser.add_argument("--microbatch", type=int, default=1)
    parser.add_argument("--generation-chunk", type=int, default=8)
    args = parser.parse_args()
    matched = args.experiment == "matched"
    if args.seeds and (not matched or len(set(args.seeds)) != len(args.seeds)
                       or any(s < 0 or s >= 2**32 for s in args.seeds)):
        parser.error("--seeds requires the matched experiment and distinct unsigned 32-bit seeds")
    if args.published_teachers and (args.accuracy_teacher or args.format_teacher):
        parser.error("choose either --published-teachers or individual teacher paths")
    cells = MATCHED_CELLS if matched else CELLS
    if args.output is None:
        args.output = Path("outputs-matched" if matched else "outputs")
    jobs = {f"{arm}-{size}": (arm, size) for arm, sizes in cells.items() for size in sizes}
    if args.only:
        if args.only not in jobs:
            parser.error(f"unknown cell {args.only}")
        jobs = {args.only: jobs[args.only]}
    if args.list:
        for seed in args.seeds or [None]:
            for name, (arm, batch) in jobs.items():
                print(matched_name(arm, batch, seed) if seed is not None else name)
        return
    if min(args.gpus, args.microbatch, args.generation_chunk, args.prompt_budget) < 1:
        parser.error("batch sizes, GPU count, and budget must be positive")
    if args.prompt_budget % 128:
        parser.error("use a prompt budget divisible by 128 to give all cells equal budgets")
    if any(size % (args.microbatch * args.gpus) for _, size in jobs.values()):
        parser.error("each global answer batch must be divisible by GPUs times microbatch")

    common = ["--toolrl", str(args.toolrl.resolve()), "--student", args.student,
              "--prompt-budget", str(args.prompt_budget), "--microbatch", str(args.microbatch),
              "--generation-chunk", str(args.generation_chunk)]

    def launch(arm, batch, directory, extra=()):
        distributed = (["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={args.gpus}"]
                       if args.gpus > 1 else [])
        command = [sys.executable, *distributed, str(ROOT / "train.py"),
                   "--arm", arm, "--batch", str(batch), "--output", str(directory.resolve()),
                   *common, *extra]
        subprocess.run(command, check=True)

    teachers = []
    for profile in TEACHERS:
        checkpoint = getattr(args, f"{profile}_teacher")
        if args.published_teachers:
            from huggingface_hub import snapshot_download
            key = f"teacher-{profile}"
            checkpoint = snapshot_download(f"oldpilluwu/mopd-{key}", revision=TEACHER_REVISIONS[key])
        elif not checkpoint:
            launch(profile, 1024, args.output / f"teacher-{profile}")
            checkpoint = str(args.output.resolve() / f"teacher-{profile}" / "model")
        teachers.extend([f"--{profile}-teacher", checkpoint])
    for seed in args.seeds or [None]:
        directory = args.output if seed is None else args.output / f"seed-{seed}"
        seed_option = [] if seed is None else ["--seed", str(seed)]
        for name, (arm, batch) in jobs.items():
            launch(arm, batch, directory / name, [*teachers, *seed_option])
        if matched and not args.only:
            workers = min(args.gpus, len(jobs))
            distributed = (["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={workers}"]
                           if workers > 1 else [])
            subprocess.run([sys.executable, *distributed, str(ROOT / "benchmark_eval.py"),
                            "--output", str(directory), "--runs", *jobs], check=True)
    if not args.only:
        seed_options = ["--seeds", *map(str, args.seeds)] if args.seeds else []
        subprocess.run([sys.executable, str(ROOT / "report.py"), str(args.output),
                        "--experiment", args.experiment, *seed_options], check=True)


if __name__ == "__main__":
    main()
