import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path

import torch
from accelerate import PartialState
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from transformers.integrations.integration_utils import rewrite_logs
from transformers.trainer_utils import get_last_checkpoint
from trl import GRPOConfig

from rlla import load_split, prompt_stream, reward_functions
from suite import (ADVANTAGE_CLIP, D_STYLE_CELLS, EXACT_ARM, FOLLOWUP_CELLS, MATCHED_METHODS,
                   REVERSE_KL_ARMS, STUDENT_CELLS, STUDENT_TOPK_CELLS, TEACHERS, matched_name)
from trainer import DistillTrainer
from tracking import enabled, log_results, start_run


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


@torch.inference_mode()
def evaluate(model, tokenizer, dataset, rewards, state, chunk_size, max_new_tokens):
    model.eval()
    totals = torch.zeros(3, dtype=torch.float64, device=state.device)
    rows = []
    indices = range(state.process_index, len(dataset), state.num_processes)
    config = GenerationConfig(do_sample=False, max_new_tokens=max_new_tokens,
                              pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    for offset in range(0, len(indices), chunk_size):
        records = dataset[list(indices[offset:offset + chunk_size])]
        encoded = tokenizer.apply_chat_template(records["prompt"], add_generation_prompt=True,
                                                padding=True, return_dict=True, return_tensors="pt")
        encoded = encoded.to(state.device)
        with torch.autocast(state.device.type, dtype=torch.bfloat16,
                            enabled=state.device.type == "cuda" and torch.cuda.is_bf16_supported()):
            output = model.generate(input_ids=encoded.input_ids, attention_mask=encoded.attention_mask,
                                    generation_config=config, use_cache=True)
        text = tokenizer.batch_decode(output[:, encoded.input_ids.shape[1]:], skip_special_tokens=True)
        completions = [[{"content": answer}] for answer in text]
        accuracy, formatting = [fn(completions, records["reward_model"]) for fn in rewards]
        totals += totals.new_tensor([sum(accuracy), sum(formatting), len(text)])
        for i, prompt, answer, acc, fmt in zip(indices[offset:offset + chunk_size], records["prompt"],
                                               text, accuracy, formatting, strict=True):
            rows.append(dict(index=i, prompt=json.dumps(prompt, ensure_ascii=False), answer=answer,
                             accuracy_reward=acc, format_pass=fmt))
    if state.num_processes > 1:
        torch.distributed.all_reduce(totals)
        gathered = [None] * state.num_processes if state.is_main_process else None
        torch.distributed.gather_object(rows, gathered, dst=0)
        if state.is_main_process:
            rows = sorted((row for part in gathered for row in part), key=lambda row: row["index"])
    accuracy, formatting, count = totals.tolist()
    return {"held_out_prompts": int(count), "accuracy_reward": accuracy / count,
            "format_pass_rate": formatting / count}, rows


def main():
    parser = argparse.ArgumentParser(description="Train a single RLLA teacher or distillation cell.")
    parser.add_argument("--arm", choices=[*STUDENT_CELLS, *TEACHERS], required=True)
    parser.add_argument("--batch", type=int, required=True, help="global answers per optimizer update")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--toolrl", type=Path, default=Path(".cache/ToolRL"))
    parser.add_argument("--student", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--accuracy-teacher")
    parser.add_argument("--format-teacher")
    parser.add_argument("--seed", type=int, help="paired training seed for a matched student")
    parser.add_argument("--prompt-budget", type=int, default=19200)
    parser.add_argument("--microbatch", type=int, default=1)
    parser.add_argument("--generation-chunk", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    args = parser.parse_args()
    if args.seed is not None and (args.arm not in MATCHED_METHODS or not 0 <= args.seed < 2**32):
        parser.error("--seed requires a matched arm and an unsigned 32-bit seed")

    state = PartialState()
    width = state.num_processes * args.microbatch
    if min(width, args.batch, args.generation_chunk, args.prompt_budget, args.max_new_tokens) < 1:
        parser.error("batch sizes, generation length, and budget must be positive")
    if args.batch % 8 or args.batch % width or args.prompt_budget * 8 % args.batch:
        parser.error("batch must fit whole groups and microbatches, and divide the rollout budget")
    if args.arm in STUDENT_CELLS and not (args.accuracy_teacher and args.format_teacher):
        parser.error("both teacher checkpoints are required for a student job")
    output = args.output
    steps = args.prompt_budget * 8 // args.batch
    manifest = {**vars(args), "output": str(output.resolve()), "toolrl": str(args.toolrl.resolve()),
                "world_size": state.num_processes, "optimizer_steps": steps,
                "trainable_parameter_dtype": "float32", "loss_reduction": "mean_tokens_then_mean_answers",
                "distillation_coefficient": 1.0 if args.arm in STUDENT_CELLS else 0.0,
                "advantage_clip": ADVANTAGE_CLIP if args.arm in REVERSE_KL_ARMS else None}
    if args.arm in FOLLOWUP_CELLS:
        manifest["loss_reduction"] = "sum_tokens_then_mean_answers"
    if args.arm in MATCHED_METHODS and (args.arm != "D" or args.seed is not None):
        manifest.update(distillation_top_k=16,
                        teacher_policy={"smopd": "pooled", "smopd-routed": "one_per_answer",
                                        "D": "pooled", "D-routed": "one_per_answer",
                                        "reverse-mixture": "arithmetic_mixture", "reverse-routed": "one_per_answer",
                                        EXACT_ARM: "exact_average_top16"}[args.arm],
                        teacher_weights=[0.5, 0.5], anchor_reward_weights=[0.5, 0.5],
                        rollouts_per_prompt=8, learning_rate=1e-6, rollout_temperature=1.0)
    if args.arm in STUDENT_TOPK_CELLS:
        manifest.update(experiment="reverse-topk", kl_direction="student_to_teacher",
                        distillation_support="student_top16", normalize_on_support=True)
    run_name = output.name
    group = output.resolve().parent.name
    if args.seed is None:
        del manifest["seed"]  # Keep manifests from the original single-run launcher resumable.
    else:
        run_name = matched_name(args.arm, args.batch, args.seed)
        group = output.resolve().parents[1].name
        manifest.setdefault("experiment", "d-style" if args.arm in D_STYLE_CELLS else "matched")
        manifest["method"] = MATCHED_METHODS[args.arm]
    if state.is_main_process:
        output.mkdir(parents=True, exist_ok=True)
        config_path = output / "run.json"
        if config_path.exists() and json.loads(config_path.read_text()) != manifest:
            raise ValueError(f"Different configuration already recorded in {output}. Choose a new output directory.")
        write_json(config_path, manifest)
    state.wait_for_everyone()
    completed = (output / "metrics.json").exists() and (output / "model/config.json").exists()
    logged = output / "wandb-logged.txt"
    skip = completed and (logged.exists() or not enabled())
    state.wait_for_everyone()
    if skip:
        state.print(f"Completed {output}")
        return
    context = nullcontext(None)
    backfill = completed and not (output / "wandb-run-id.txt").exists()
    if state.is_main_process and enabled():
        context = start_run(output, run_name, group,
                            "student" if args.arm in STUDENT_CELLS else "teacher", manifest)
    with context as run:
        if completed:
            if run is not None:
                checkpoint = get_last_checkpoint(str(output))
                if backfill and checkpoint:
                    history = json.loads((Path(checkpoint) / "trainer_state.json").read_text())["log_history"]
                    for row in history:
                        run.log({**rewrite_logs(row), "train/global_step": row["step"]})
                metrics = json.loads((output / "metrics.json").read_text())
                log_results(run, output, metrics)
        else:
            train_job(args, state, width, steps, run, run_name)
    if state.is_main_process and enabled():
        logged.touch()
    state.wait_for_everyone()


def train_job(args, state, width, steps, run, run_name):
    output = args.output
    rewards = reward_functions(args.toolrl)
    tokenizer = AutoTokenizer.from_pretrained(args.student, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    bf16 = state.device.type == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float32
    # AdamW updates these parameters directly. In bf16 many 1e-6 updates round to zero.
    student = AutoModelForCausalLM.from_pretrained(args.student, dtype=torch.float32)
    teachers = []
    if args.arm in STUDENT_CELLS:
        for path in [args.accuracy_teacher, args.format_teacher]:
            if AutoTokenizer.from_pretrained(path).get_vocab() != tokenizer.get_vocab():
                raise ValueError(f"Teacher token IDs differ from student token IDs: {path}")
            teacher = AutoModelForCausalLM.from_pretrained(path, dtype=dtype)
            if teacher.config.vocab_size != student.config.vocab_size:
                raise ValueError(f"Teacher output vocabulary differs from student: {path}")
            teachers.append(teacher.requires_grad_(False).eval().to(state.device))
    weights = {"accuracy": [0.9, 0.1], "format": [0.1, 0.9]}.get(args.arm, [0.5, 0.5])
    config = GRPOConfig(
        output_dir=str(output), per_device_train_batch_size=args.microbatch,
        gradient_accumulation_steps=args.batch // width, num_generations=8, num_iterations=1,
        max_steps=steps, learning_rate=1e-6, lr_scheduler_type="constant", beta=0.0,
        multi_objective_aggregation="normalize_then_sum", reward_weights=weights,
        loss_type="grpo", temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
        max_completion_length=args.max_new_tokens, disable_dropout=True,
        bf16=bf16, use_cpu=state.device.type == "cpu", gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, ddp_find_unused_parameters=False,
        shuffle_dataset=False, remove_unused_columns=False, logging_steps=1,
        save_steps=min(50, steps), save_total_limit=2, report_to="wandb" if enabled() else "none",
        run_name=run_name, log_completions=enabled() and os.getenv("MOPD_LOG_COMPLETIONS", "1") != "0",
        num_completions_to_print=0,
        **({"seed": args.seed, "data_seed": args.seed} if args.seed is not None else {}),
    )
    dataset = prompt_stream(load_split(args.toolrl, "train"), args.prompt_budget, config.seed)
    trainer = DistillTrainer(model=student, processing_class=tokenizer, args=config, train_dataset=dataset,
                             reward_funcs=rewards, teachers=teachers, arm=args.arm,
                             generation_chunk=args.generation_chunk)
    trainer.train(resume_from_checkpoint=get_last_checkpoint(str(output)))
    trainer.save_model(str(output / "model"))
    state.wait_for_everyone()
    test = load_split(args.toolrl, "test")
    metrics, rows = evaluate(trainer.accelerator.unwrap_model(trainer.model_wrapped), tokenizer, test,
                       rewards, state, args.generation_chunk, args.max_new_tokens)
    if state.is_main_process:
        history = trainer.state.log_history
        if args.arm in FOLLOWUP_CELLS or args.arm in STUDENT_TOPK_CELLS or (args.arm in D_STYLE_CELLS and args.seed is not None):
            metrics["rlla_mean"] = metrics["accuracy_reward"] + metrics["format_pass_rate"]
        if args.seed is not None:
            metrics["seed"] = args.seed
        metrics.update(arm=args.arm, answers_per_update=args.batch, prompts=args.prompt_budget,
                       optimizer_steps=trainer.state.global_step,
                       teacher_scored_tokens=int(sum(row.get("teacher_scored_tokens", 0) for row in history)),
                       training_gpu_hours=(sum(row.get("step_time", 0) for row in history)
                                           * state.num_processes / 3600 if state.device.type == "cuda" else 0))
        write_json(output / "eval_predictions.json", rows)
        write_json(output / "metrics.json", metrics)
        if run is not None:
            log_results(run, output, metrics)
    state.wait_for_everyone()


if __name__ == "__main__":
    main()
