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
from suite import ADVANTAGE_CLIP, CELLS, FUSION_MODE, REVERSE_KL_ARMS, TEACHERS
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
    parser.add_argument("--arm", choices=[*CELLS, *TEACHERS], required=True)
    parser.add_argument("--batch", type=int, required=True, help="global answers per optimizer update")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--toolrl", type=Path, default=Path(".cache/ToolRL"))
    parser.add_argument("--student", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--accuracy-teacher")
    parser.add_argument("--format-teacher")
    parser.add_argument("--prompt-budget", type=int, default=19200)
    parser.add_argument("--microbatch", type=int, default=1)
    parser.add_argument("--generation-chunk", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--accuracy-weight", type=float, default=0.5,
                        help="arms C and F: weight of the accuracy teacher and reward (format gets the rest)")
    parser.add_argument("--unseen-prompts", type=int, default=0,
                        help="hold this many training prompts out of training and evaluate on them too")
    parser.add_argument("--seed", type=int, default=42, help="training prompt order and sampling")
    parser.add_argument("--no-checkpoints", action="store_true", help="save only the final model")
    args = parser.parse_args()

    state = PartialState()
    width = state.num_processes * args.microbatch
    if min(width, args.batch, args.generation_chunk, args.prompt_budget, args.max_new_tokens) < 1:
        parser.error("batch sizes, generation length, and budget must be positive")
    if args.batch % 8 or args.batch % width or args.prompt_budget * 8 % args.batch:
        parser.error("batch must fit whole groups and microbatches, and divide the rollout budget")
    if args.arm in CELLS and not (args.accuracy_teacher and args.format_teacher):
        parser.error("both teacher checkpoints are required for a student job")
    if not 0 < args.accuracy_weight < 1 or (args.accuracy_weight != 0.5 and args.arm not in FUSION_MODE):
        parser.error("--accuracy-weight must be between 0 and 1 and applies only to arms C and F")
    output = args.output
    steps = args.prompt_budget * 8 // args.batch
    manifest = {**vars(args), "output": str(output.resolve()), "toolrl": str(args.toolrl.resolve()),
                "world_size": state.num_processes, "optimizer_steps": steps,
                "trainable_parameter_dtype": "float32", "loss_reduction": "mean_tokens_then_mean_answers",
                "distillation_coefficient": 1.0 if args.arm in CELLS else 0.0,
                "advantage_clip": ADVANTAGE_CLIP if args.arm in REVERSE_KL_ARMS else None}
    # Keep run.json unchanged at the defaults, so runs recorded before these options still resume.
    for name in ("accuracy_weight", "unseen_prompts", "seed", "no_checkpoints"):
        if manifest[name] == parser.get_default(name):
            del manifest[name]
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
        context = start_run(output, output.name, output.resolve().parent.name,
                            "student" if args.arm in CELLS else "teacher", manifest)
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
            train_job(args, state, width, steps, run)
    if state.is_main_process and enabled():
        logged.touch()
    state.wait_for_everyone()


def train_job(args, state, width, steps, run):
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
    if args.arm in CELLS:
        for path in [args.accuracy_teacher, args.format_teacher]:
            if AutoTokenizer.from_pretrained(path).get_vocab() != tokenizer.get_vocab():
                raise ValueError(f"Teacher token IDs differ from student token IDs: {path}")
            teacher = AutoModelForCausalLM.from_pretrained(path, dtype=dtype)
            if teacher.config.vocab_size != student.config.vocab_size:
                raise ValueError(f"Teacher output vocabulary differs from student: {path}")
            teachers.append(teacher.requires_grad_(False).eval().to(state.device))
    weights = {"accuracy": [0.9, 0.1], "format": [0.1, 0.9]}.get(
        args.arm, [args.accuracy_weight, 1 - args.accuracy_weight])
    config = GRPOConfig(
        output_dir=str(output), seed=args.seed, per_device_train_batch_size=args.microbatch,
        gradient_accumulation_steps=args.batch // width, num_generations=8, num_iterations=1,
        max_steps=steps, learning_rate=1e-6, lr_scheduler_type="constant", beta=0.0,
        multi_objective_aggregation="normalize_then_sum", reward_weights=weights,
        loss_type="grpo", temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
        max_completion_length=args.max_new_tokens, disable_dropout=True,
        bf16=bf16, use_cpu=state.device.type == "cpu", gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, ddp_find_unused_parameters=False,
        shuffle_dataset=False, remove_unused_columns=False, logging_steps=1,
        save_strategy="no" if args.no_checkpoints else "steps",
        save_steps=min(50, steps), save_total_limit=2, report_to="wandb" if enabled() else "none",
        run_name=output.name, log_completions=enabled() and os.getenv("MOPD_LOG_COMPLETIONS", "1") != "0",
        num_completions_to_print=0,
    )
    train = load_split(args.toolrl, "train")
    if args.unseen_prompts:
        # Set the evaluation prompts aside before building the (possibly multi-epoch) training stream.
        shuffled = prompt_stream(train, len(train))
        cut = len(train) - args.unseen_prompts
        train, unseen = shuffled.select(range(cut)), shuffled.select(range(cut, len(shuffled)))
    dataset = prompt_stream(train, args.prompt_budget, args.seed)
    trainer = DistillTrainer(model=student, processing_class=tokenizer, args=config, train_dataset=dataset,
                             reward_funcs=rewards, teachers=teachers, arm=args.arm,
                             generation_chunk=args.generation_chunk, accuracy_weight=args.accuracy_weight)
    trainer.train(resume_from_checkpoint=get_last_checkpoint(str(output)))
    trainer.save_model(str(output / "model"))
    state.wait_for_everyone()
    test = load_split(args.toolrl, "test")
    metrics, rows = evaluate(trainer.accelerator.unwrap_model(trainer.model_wrapped), tokenizer, test,
                       rewards, state, args.generation_chunk, args.max_new_tokens)
    if args.unseen_prompts:
        extra, extra_rows = evaluate(trainer.accelerator.unwrap_model(trainer.model_wrapped), tokenizer, unseen,
                                     rewards, state, args.generation_chunk, args.max_new_tokens)
        metrics.update({f"unseen_{key}": value for key, value in extra.items()})
        if state.is_main_process:
            write_json(output / "unseen_predictions.json", extra_rows)
    if state.is_main_process:
        history = trainer.state.log_history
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
