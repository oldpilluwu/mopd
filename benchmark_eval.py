"""Evaluate saved tool-calling checkpoints on BFCL-v4 AST and API-Bank exact match."""

import argparse
import hashlib
import json
import os
import re
from copy import deepcopy
from pathlib import Path
from statistics import mean
from urllib.request import urlopen

from filelock import FileLock

from suite import STUDENT_CELLS, TEACHER_REVISIONS, TEACHERS, matched_name
from vendor.bfcl_ast.ast_checker import ast_checker
from vendor.bfcl_ast.enums import Language
from vendor.bfcl_ast.prompt import format_function_docs
from vendor.toolrl_prompt import format_prompt


ROOT = Path(__file__).resolve().parent
GORILLA = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
TOOLRL = "8cee13ec0ca72f0461da372a93a6fd8140dbb840"
URLS = {
    "bfcl": f"https://raw.githubusercontent.com/ShishirPatil/gorilla/{GORILLA}/berkeley-function-call-leaderboard/bfcl_eval/data",
    "api-bank": f"https://raw.githubusercontent.com/qiancheng0/ToolRL/{TOOLRL}/benchmarks/API-Bank",
}
SIMPLE = ("simple_python", "simple_java", "simple_javascript")
OTHER = ("multiple", "parallel", "parallel_multiple")
LIVE = ("live_simple", "live_multiple", "live_parallel", "live_parallel_multiple")
LEVEL_COUNTS = {"L1": 399, "L2": 67, "L3": 131}
RUNS = [f"teacher-{t}" for t in TEACHERS] + [f"{a}-{b}" for a, sizes in STUDENT_CELLS.items() for b in sizes]
PUBLISHED_REVISIONS = {
    **TEACHER_REVISIONS,
    "A-1024": "48c9813a56c4f5ab07bd2cfaa4d968fd79eb9a2c",
    "B-64": "11236d6d7ed88fbbac3406ab17b4e25ad57a2ee9",
    "B-256": "bf431254234977695287824accbb7ccf2b5c5103",
    "B-1024": "7c67363475ac369878a9fc75bf676986ff0ec8cc",
    "C-64": "e65bb68c557fb5e75ac37386e6a4f1f37cff23e8",
    "C-256": "94e3da7bec060cae2dea4d0fe9c96a68dd12f20e",
    "C-1024": "04a2b692389cf29704b252c5e574eeec4bb3cc5b",
    "D-1024": "4579cab81f701b9bc9446de60963b761d7e3bdbf",
    "E-1024": "70e93e287541c9b722d38f6b4200aebae79ae4fd",
}


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def prepare(cache, benches):
    cache.mkdir(parents=True, exist_ok=True)
    with FileLock(cache / "download.lock"):
        for line in (ROOT / "benchmark_data.sha256").read_text().splitlines():
            digest, relative = line.split()
            bench, filename = relative.split("/", 1)
            if bench not in benches:
                continue
            path = cache / relative
            if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
                continue
            print(f"Downloading {relative}", flush=True)
            with urlopen(f"{URLS[bench]}/{filename}", timeout=120) as response:
                raw = response.read().replace(b"\r\n", b"\n")
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"Checksum mismatch for {relative}")
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".tmp")
            temp.write_bytes(raw)
            temp.replace(path)


def json_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_categories(cache, bench):
    if bench == "api-bank":
        for level, count in LEVEL_COUNTS.items():
            path = cache / bench / f"level-{level[1:]}-api_processed.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            if len(data) != count:
                raise ValueError(f"Expected {count} items in {path}")
            items = []
            for index, row in enumerate(data):
                gold = row["answer"]
                if isinstance(gold, list):
                    gold, = gold
                messages = [{"role": role, "content": row[role]} for role in ("system", "user")]
                items.append(dict(id=f"{level}-{index}", messages=messages, gold=gold))
            yield level, items
        return

    for category in (*SIMPLE, *OTHER, *LIVE):
        name = f"BFCL_v4_{category}.json"
        questions = json_lines(cache / bench / name)
        answers = json_lines(cache / bench / "possible_answer" / name)
        gold = {row["id"]: row["ground_truth"] for row in answers}
        ids = {row["id"] for row in questions}
        if ids != gold.keys() or len(ids) != len(questions) or len(ids) != len(answers):
            raise ValueError(f"Question and answer IDs differ in {category}")
        items = []
        for row in questions:
            turns, = row["question"]
            docs = format_function_docs(deepcopy(row["function"]), category)
            items.append(dict(id=row["id"], messages=format_prompt(turns, docs),
                              tools=row["function"], gold=gold[row["id"]]))
        yield category, items


def parse_calls(text):
    # The checkpoint emits one JSON object per call. Never execute generated code.
    text = text.rsplit("</think>", 1)[-1].strip()
    blocks = re.findall(r"<tool_call>(.*?)</tool_call>", text, flags=re.DOTALL)
    if text.startswith("{") and not blocks:
        blocks = [text]
    calls = []
    decoder = json.JSONDecoder()
    for block in blocks:
        remaining = block.strip()
        while remaining:
            try:
                call, end = decoder.raw_decode(remaining)
            except ValueError:
                return []
            if not isinstance(call, dict) or not isinstance(call.get("name"), str):
                return []
            if not isinstance(call.get("parameters"), dict):
                return []
            calls.append(call)
            remaining = remaining[end:].lstrip()
    return calls


def grade(bench, category, item, calls):
    if bench == "api-bank":
        gold = item["gold"]
        return any(c["name"] == gold["name"] and c["parameters"] == gold["parameters"]
                   for c in calls)
    if not calls:
        return False
    lang = {"simple_java": Language.JAVA, "simple_javascript": Language.JAVASCRIPT}
    decoded = [{c["name"]: c["parameters"]} for c in calls]
    try:
        result = ast_checker(item["tools"], decoded, item["gold"],
                             lang.get(category, Language.PYTHON), category, "mopd")
    except (ValueError, TypeError, AttributeError, IndexError):
        # Upstream language converters can reject malformed model argument literals.
        return False
    return bool(result["valid"])


def summarize(bench, categories):
    scores = {c: mean(row["correct"] for row in rows) for c, rows in categories.items()}
    metrics = {f"{bench}/{c}": 100 * score for c, score in scores.items()}
    if bench == "api-bank":
        total = sum(map(len, categories.values()))
        hits = sum(row["correct"] for rows in categories.values() for row in rows)
        metrics["api-bank/exact_micro"] = 100 * hits / total
    else:
        # BFCL weights the three simple languages equally within non-live simple.
        non_live = mean([mean(scores[c] for c in SIMPLE), *(scores[c] for c in OTHER)])
        live = mean(row["correct"] for c in LIVE for row in categories[c])
        metrics.update({"bfcl/non_live_ast": 100 * non_live, "bfcl/live_ast": 100 * live,
                        "bfcl/ast": 100 * mean([non_live, live])})
    return metrics


class Generator:
    def __init__(self, model_path, device, revision=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype, revision=revision).to(device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left", revision=revision)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.device = device

    def generate(self, items):
        import torch
        from transformers import GenerationConfig

        tokens = self.tokenizer.apply_chat_template(
            [item["messages"] for item in items], add_generation_prompt=True,
            return_dict=True, return_tensors="pt", padding=True,
        ).to(self.device)
        config = GenerationConfig(do_sample=False, max_new_tokens=1024,
                                  pad_token_id=self.tokenizer.pad_token_id,
                                  eos_token_id=self.tokenizer.eos_token_id)
        with torch.inference_mode():
            result = self.model.generate(input_ids=tokens.input_ids, attention_mask=tokens.attention_mask,
                                         generation_config=config)
        return self.tokenizer.batch_decode(result[:, tokens.input_ids.shape[1]:], skip_special_tokens=True)


def evaluate_run(args, name, device):
    from tracking import enabled, start_run

    display_name = name
    group = args.output.resolve().name
    if args.published:
        model_path = f"oldpilluwu/mopd-{name}"
        revision = PUBLISHED_REVISIONS[name]
        source = dict(checkpoint=model_path, checkpoint_revision=revision)
    else:
        model_path = (args.output / name / "model").resolve()
        revision = None
        source = dict(checkpoint=str(model_path), weights={
            p.name: [p.stat().st_size, p.stat().st_mtime_ns]
            for p in sorted(model_path.glob("*.safetensors"))
        })
        config_file = model_path.parent / "run.json"
        if config_file.exists():
            training = json.loads(config_file.read_text())
            if training.get("experiment") in ("matched", "d-style", "reverse-topk") and "seed" in training:
                source.update({key: training[key] for key in ("arm", "seed", "method", "experiment")})
                display_name = matched_name(training["arm"], training["batch"], training["seed"])
                group = args.output.resolve().parent.name
    generator = None
    for bench in args.benchmarks:
        directory = args.output / name / "benchmarks" / bench
        directory.mkdir(parents=True, exist_ok=True)
        with FileLock(directory / "eval.lock"):
            manifest = dict(**source, benchmark=bench,
                            revision=GORILLA if bench == "bfcl" else TOOLRL,
                            protocol=1, max_new_tokens=1024, decoding="greedy")
            manifest_file = directory / "config.json"
            if manifest_file.exists() and json.loads(manifest_file.read_text()) != manifest:
                raise ValueError(f"Checkpoint or protocol changed; move previous results from {directory}")
            write_json(manifest_file, manifest)
            categories = {}
            for category, items in load_categories(args.cache, bench):
                path = directory / f"{category}.json"
                if path.exists():
                    rows = json.loads(path.read_text(encoding="utf-8"))
                    if [r["id"] for r in rows] != [item["id"] for item in items]:
                        raise ValueError(f"Incomplete or mismatched results in {path}")
                else:
                    if generator is None:
                        generator = Generator(model_path, device, revision)
                    rows = []
                    print(f"{name}: {bench}/{category} ({len(items)} prompts)", flush=True)
                    for i in range(0, len(items), args.batch_size):
                        batch = items[i:i + args.batch_size]
                        for item, answer in zip(batch, generator.generate(batch), strict=True):
                            calls = parse_calls(answer)
                            rows.append(dict(id=item["id"], question=item["messages"][-1]["content"],
                                             reference=item["gold"], answer=answer, calls=calls,
                                             correct=grade(bench, category, item, calls)))
                    write_json(path, rows)
                categories[category] = rows
            metrics = summarize(bench, categories)
            write_json(directory / "metrics.json", metrics)
            print(name, json.dumps(metrics), flush=True)
            logged = directory / "wandb-logged.txt"
            if enabled() and not logged.exists():
                import wandb
                label = {"bfcl": "BFCL AST", "api-bank": "API-Bank exact"}[bench]
                run_name = f"{display_name} | {label}" if "seed" in source else f"{name}-{bench}"
                with start_run(directory, run_name, group,
                               "benchmark", manifest) as run:
                    table = wandb.Table(columns=["category", "id", "question", "reference", "answer", "correct"])
                    for category, rows in categories.items():
                        for row in rows:
                            table.add_data(category, row["id"], row["question"], json.dumps(row["reference"]),
                                           row["answer"], row["correct"])
                    run.summary.update(metrics)
                    run.log({**metrics, f"{bench}/predictions": table})
                logged.touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs-fp32"), help="training suite output")
    parser.add_argument("--published", action="store_true", help="load the eleven pinned oldpilluwu/mopd-* Hub models")
    parser.add_argument("--runs", nargs="+", choices=RUNS, help="default: every saved suite model")
    parser.add_argument("--benchmarks", nargs="+", choices=list(URLS), default=list(URLS))
    parser.add_argument("--cache", type=Path, default=Path(".cache/smopd-benchmarks"))
    parser.add_argument("--batch-size", type=int, default=8, help="prompts per inference batch per GPU")
    parser.add_argument("--prepare", action="store_true", help="download and verify benchmark data, then exit")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    prepare(args.cache, args.benchmarks)
    if args.prepare:
        return
    saved = list(PUBLISHED_REVISIONS) if args.published else [
        r for r in RUNS if (args.output / r / "model/config.json").is_file()
    ]
    selected = args.runs or saved
    if not selected or set(selected) - set(saved):
        parser.error(f"Requested checkpoints are unavailable. Saved models under {args.output}: {saved}")
    rank = int(os.getenv("RANK", 0))
    world = int(os.getenv("WORLD_SIZE", 1))
    import torch
    device = "cpu"
    if torch.cuda.is_available():
        local_rank = int(os.getenv("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
    for name in selected[rank::world]:
        evaluate_run(args, name, device)


if __name__ == "__main__":
    main()
