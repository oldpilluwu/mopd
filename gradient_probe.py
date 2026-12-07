"""Measure paired forward-KL gradient differences on fixed student-generated answers."""

import argparse
from datetime import timedelta
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from accelerate import PartialState
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from rlla import load_split
from tracking import enabled, start_run
from trainer import completion_logits, exact_target, pooled_target, top_candidates


WEIGHTS = (0.5, 0.8)  # Accuracy teacher probability
GROUP = 8


class GradientSketch:
    """One shared signed hash projection of all unique student parameters."""

    def __init__(self, model, width, seed):
        self.parameters = list(model.parameters())
        self.width = width
        device = self.parameters[0].device
        rng = torch.Generator(device=device).manual_seed(seed)
        # Bins [0,width) and [width,2*width) represent positive and negative signs.
        self.bins = [torch.randint(2 * width, (p.numel(),), generator=rng, device=device,
                                   dtype=torch.int32) for p in self.parameters]

    def project(self, objective, retain_graph):
        grads = torch.autograd.grad(objective, self.parameters, retain_graph=retain_graph)
        result = objective.new_zeros(2 * self.width)
        for grad, bins in zip(grads, self.bins, strict=True):
            result.index_add_(0, bins, grad.reshape(-1))
        return (result[:self.width] - result[self.width:]).cpu()


def differences(logits, candidates):
    # The student log-normalizer, target entropy derivative and shared GDPO
    # gradient cancel in every difference at this fixed checkpoint and rollout.
    def cross_entropy_part(target):
        ids, mass = target
        return -(mass * logits.gather(-1, ids)).sum()

    individual = [cross_entropy_part((ids, scores.softmax(-1))) for scores, ids in candidates]
    losses = [individual[0] - individual[1]]
    for weight in WEIGHTS:
        shifted = [(scores + math.log(w), ids)
                   for (scores, ids), w in zip(candidates, (weight, 1 - weight), strict=True)]
        losses.append(cross_entropy_part(exact_target(candidates, weight))
                      - cross_entropy_part(pooled_target(shifted)))
    return losses


def atomic_save(value, path):
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    temp.replace(path)


def score_prompts(args, state, data, indices):
    assigned = range(state.process_index, len(indices), state.num_processes)
    pending = [i for i in assigned if not (args.output / f"prompt-{i:04}.pt").is_file()]
    if not pending:
        return
    device = state.device
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    student = AutoModelForCausalLM.from_pretrained(args.student, dtype=torch.float32).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.student)
    teachers = []
    for source in (args.accuracy_teacher, args.format_teacher):
        if AutoTokenizer.from_pretrained(source).get_vocab() != tokenizer.get_vocab():
            raise ValueError(f"Teacher vocabulary differs: {source}")
        teacher = AutoModelForCausalLM.from_pretrained(source, dtype=torch.bfloat16 if bf16 else torch.float32)
        teachers.append(teacher.to(device).requires_grad_(False).eval())
    sketch = GradientSketch(student, args.sketch_width, args.seed)
    config = GenerationConfig(do_sample=True, temperature=1., top_p=1., top_k=0,
                              max_new_tokens=args.max_new_tokens, num_return_sequences=GROUP,
                              eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id)
    for i in pending:
        prompt = tokenizer.apply_chat_template(data[indices[i]]["prompt"], add_generation_prompt=True,
                                               return_tensors="pt").to(device)
        torch.manual_seed(args.seed + i)
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            outputs = student.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt), generation_config=config)
        answers = []
        for output in outputs:
            answer = output[prompt.shape[1]:]
            eos = (answer == tokenizer.eos_token_id).nonzero()
            length = int(eos[0].item()) + 1 if eos.numel() else answer.numel()
            ids = output[:prompt.shape[1] + length].unsqueeze(0).clone()
            mask = torch.ones_like(ids)
            with torch.no_grad():
                candidates = [top_candidates(completion_logits(t, ids, mask, length)) for t in teachers]
            logits = completion_logits(student, ids, mask, length)
            losses = differences(logits, candidates)
            vectors = [sketch.project(loss, retain_graph=j < len(losses)-1) for j, loss in enumerate(losses)]
            answers.append(dict(tokens=answer[:length].cpu(), gradients=torch.stack(vectors),
                                candidates=[(scores.cpu(), tokens.cpu()) for scores, tokens in candidates]))
            del logits, losses
        atomic_save(dict(index=indices[i], prompt=prompt.cpu(), answers=answers), args.output / f"prompt-{i:04}.pt")
        print(f"Saved prompt {i+1}/{len(indices)} on rank {state.process_index}", flush=True)


def measure(vectors, batches, repeats, seed):
    # One coin per entire answer. The same prompt groups and routing draws are
    # used for both references. Average over answers after summing valid tokens.
    rng = np.random.default_rng(seed)
    trials = []
    for batch in batches:
        for trial in range(repeats):
            groups = rng.choice(len(vectors), batch // GROUP, replace=False)
            sample = vectors[groups].reshape(batch, 1 + len(WEIGHTS), -1)
            coins = rng.random(batch)
            delta = sample[:, 0, :]
            for j, weight in enumerate(WEIGHTS):
                noise = (((coins < weight) - weight)[:, None] * delta).mean(0)
                bias = sample[:, j + 1, :].mean(0, dtype=np.float64)
                expected_sq = weight * (1-weight) * np.einsum("ij,ij->", delta, delta, dtype=np.float64) / batch**2
                trials.append(dict(batch=batch, repeat=trial, accuracy_weight=weight,
                                   routed_exact=float(np.linalg.norm(noise)),
                                   routed_pooled=float(np.linalg.norm(noise + bias)),
                                   exact_pooled=float(np.linalg.norm(bias)),
                                   expected_routed_exact_sq=expected_sq))
    return trials


def summarize(args):
    from matplotlib import pyplot as plt
    from report import write_table

    vectors = []
    for i in range(args.prompts):
        shard = torch.load(args.output / f"prompt-{i:04}.pt", map_location="cpu", weights_only=True)
        vectors.append(torch.stack([row["gradients"] for row in shard["answers"]]).numpy())
    vectors = np.stack(vectors)
    if not np.isfinite(vectors).all():
        raise ValueError("Non-finite gradient measurements")
    trials = measure(vectors, args.batches, args.repeats, args.seed + 1)
    write_table(args.output / "routing-draws.csv", trials)
    summary = []
    fig, axes = plt.subplots(1, len(WEIGHTS), figsize=(10, 4), sharey=True, layout="constrained")
    for w, ax in zip(WEIGHTS, axes, strict=True):
        for batch in args.batches:
            draws = [r for r in trials if r["accuracy_weight"] == w and r["batch"] == batch]
            row = dict(batch=batch, accuracy_weight=w)
            for key in ("routed_exact", "routed_pooled", "exact_pooled"):
                row[key] = float(np.sqrt(np.mean([d[key]**2 for d in draws])))
            row["routing_prediction"] = float(np.sqrt(np.mean([d["expected_routed_exact_sq"] for d in draws])))
            summary.append(row)
        series = [r for r in summary if r["accuracy_weight"] == w]
        for key, label in (("routed_exact", "Routed vs exact"), ("routed_pooled", "Routed vs pooled"),
                           ("exact_pooled", "Exact vs pooled"), ("routing_prediction", "Predicted routing error")):
            ax.plot(args.batches, [r[key] for r in series], marker="o", linestyle="--" if key=="routing_prediction" else "-", label=label)
        ax.set(xscale="log", xlabel="Answers per batch", title=f"{w:.0%} accuracy teacher")
        ax.set_xticks(args.batches, labels=args.batches)
    axes[0].set_ylabel("RMS projected gradient gap")
    axes[-1].legend()
    fig.savefig(args.output / "gradient-gaps.png", dpi=160)
    plt.close(fig)
    write_table(args.output / "gradient-summary.csv", summary)
    if enabled() and not (args.output / "wandb-logged.txt").exists():
        import wandb
        config = json.loads((args.output / "protocol.json").read_text())
        with start_run(args.output, "Teacher routing | frozen gradient comparison",
                       args.output.resolve().parents[1].name, "gradient-probe", config) as run:
            cols = list(summary[0])
            run.log({"gradient/gaps": wandb.Image(str(args.output / "gradient-gaps.png")),
                     "gradient/summary": wandb.Table(columns=cols, data=[[r[c] for c in cols] for r in summary])})
            artifact = wandb.Artifact(f"gradient-{run.id}", type="results")
            for filename in ("protocol.json", "gradient-summary.csv", "routing-draws.csv", "gradient-gaps.png"):
                artifact.add_file(str(args.output / filename))
            run.log_artifact(artifact)
        (args.output / "wandb-logged.txt").touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("student", "accuracy-teacher", "format-teacher"):
        parser.add_argument(f"--{key}", required=True)
    parser.add_argument("--toolrl", type=Path, default=Path(".cache/ToolRL"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompts", type=int, default=128)
    parser.add_argument("--batches", type=int, nargs="+", default=[64, 256, 1024])
    parser.add_argument("--repeats", type=int, default=128)
    parser.add_argument("--sketch-width", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=104729)
    args = parser.parse_args()
    data = load_split(args.toolrl, "train")
    if not 0 < args.prompts <= len(data) or min(args.repeats, args.sketch_width, args.max_new_tokens) < 1:
        parser.error("invalid sample size, repetitions, sketch width, or generation length")
    if any(b < GROUP or b % GROUP or b > args.prompts * GROUP for b in args.batches):
        parser.error("batch sizes must fit the sample and contain whole prompt groups")
    indices = random.Random(args.seed).sample(range(len(data)), args.prompts)
    # On resume a rank with completed shards may wait while another rank scores its prompts.
    state = PartialState(timeout=timedelta(hours=4))
    if state.is_main_process:
        args.output.mkdir(parents=True, exist_ok=True)
        protocol = {**vars(args), "output": str(args.output.resolve()), "toolrl": str(args.toolrl.resolve()),
                    "protocol": 1, "group_size": GROUP, "accuracy_weights": list(WEIGHTS), "indices": indices,
                    "data_sha256": hashlib.sha256((args.toolrl / "dataset/rlla_4k/train.parquet").read_bytes()).hexdigest(),
                    "weights": {str(p.resolve()): [p.stat().st_size, p.stat().st_mtime_ns]
                                for model in (args.student, args.accuracy_teacher, args.format_teacher)
                                for p in sorted(Path(model).glob("*.safetensors"))}}
        manifest = args.output / "protocol.json"
        if manifest.exists() and json.loads(manifest.read_text()) != protocol:
            raise ValueError(f"Different gradient protocol already recorded in {manifest}")
        temp = manifest.with_suffix(".tmp")
        temp.write_text(json.dumps(protocol, indent=2))
        temp.replace(manifest)
    state.wait_for_everyone()
    score_prompts(args, state, data, indices)
    state.wait_for_everyone()
    if state.is_main_process:
        summarize(args)


if __name__ == "__main__":
    main()
