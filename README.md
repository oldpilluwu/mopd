# Run the MOPD experiment on 8 H200s

## Reverse KL with the student's top 16 tokens

On a fresh eight-H200 pod using `yottalabsai/pytorch:2.9.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04`, open a Bash terminal and run:

```bash
cd /workspace
git clone --branch master https://github.com/oldpilluwu/mopd.git
cd mopd
bash setup_pod.sh
.venv/bin/wandb login --host https://api.forge.coreweave.com
bash run_reverse_topk.sh --list
```

Start the experiment in the background and watch its log:

```bash
nohup bash run_reverse_topk.sh >> reverse-top16.log 2>&1 < /dev/null &
tail -F reverse-top16.log
```

Ctrl+C closes the log viewer. The job continues while the pod is running. To resume an interrupted suite, repeat the background launch from this directory after the previous process has exited.

For each seed (42, 43, 44), the suite trains **reverse-mixture** first and **reverse-routed** second. Both start from Qwen2.5-1.5B-Instruct and reuse the pinned accuracy and format teachers on Hugging Face. Each student selects its own 16 highest-scoring tokens per position. The student and each active teacher normalize their probabilities over those same tokens. The mixture arm averages the two teacher distributions 50/50. The routed arm picks one teacher per answer with equal probability. Both minimize reverse KL plus the GDPO anchor with weight 1, averaging over valid tokens per answer. Rollout generation uses the full vocabulary.

Each run uses 150 optimizer steps, 128 prompts × 8 answers per step, a 1,024-new-token cap and a constant learning rate of 1e-6. Each checkpoint gets an 80-prompt RLLA evaluation. After each pair the suite evaluates BFCL AST and strict API-Bank. W&B logs to the `mopd` project under `rlla-qwen2.5-1.5b-reverse-top16-3seeds`. The local directory of the same name contains `matched-results.csv` and `matched-summary.csv`, including paired differences, teacher-scored tokens and training GPU-hours.

## D-style comparison on the existing pod

Train the original D control and its one-teacher variant. **D** scores every answer with both frozen teachers and keeps the top 16 pooled entries at each token. **D-routed** flips a fair coin for each complete answer, then uses only the selected teacher's top 16 entries at each token. Both average the distillation loss over each answer's valid tokens and use the same GDPO reward and loss weight.

In a terminal on the pod, run:

```bash
cd /workspace/mopd
git pull --ff-only origin master
bash run_d_style.sh --list
tmux new-session -d -s d-style -c "$PWD" 'bash run_d_style.sh >> d-style.log 2>&1'
tail -F d-style.log
```

The script uses the existing virtual environment, ToolRL data and pinned Hugging Face teachers. For each seed (42, 43, 44), all eight GPUs train D first, then D-routed. Each student starts from Qwen2.5-1.5B-Instruct and trains for 150 steps at a constant learning rate of 1e-6. Each step uses 128 prompts × 8 answers, with at most 1,024 new tokens per answer.

Each student gets an 80-prompt RLLA evaluation. After each pair, the suite runs BFCL AST and strict API-Bank. Open W&B group `rlla-qwen2.5-1.5b-d-style-3seeds` for training curves, predictions and scores. The same local directory contains `matched-results.csv` (six students) and `matched-summary.csv` (paired differences, one teacher minus both). Top-16 selection happens after choosing the teacher(s), so the routed and pooled targets can differ even when averaged over many answers.

Press Ctrl+C to leave the log viewer while training continues in tmux. If training stops, repeat the tmux launch command to resume. To run **only the new variant** across the three seeds, use `bash run_d_style.sh --only D-routed-1024` as the training command. Running the full suite later will reuse the finished routed runs.

## Earlier experiments

For **three seeds with the uploaded teachers**, follow steps 1–3 and then [launch the six students](#three-seeds-with-the-published-teachers). Step 4 launches the original nine-student batch-size study.

If those six students have finished, use the [follow-up experiment on the existing pod](#follow-up-experiment-on-the-existing-pod).

## 1. Clone the project on the cluster

Select the image `yottalabsai/pytorch:2.9.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04` on a single node with eight H200s. Open a Bash shell **inside the container**, go to the folder where you want the project, and run:

```bash
git clone --branch master https://github.com/oldpilluwu/mopd.git
cd mopd
```

This creates a `mopd` folder inside your current folder. Run all remaining commands from there. If you already cloned it, run `git pull --ff-only` inside it instead.

## 2. Create a Python environment

```bash
python -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`--system-site-packages` lets the environment reuse the container’s PyTorch 2.9.0, so it is not downloaded again. Run `source .venv/bin/activate` again in every new shell or tmux window before using the project. If `python -m venv` fails with an `ensurepip` error, run `apt-get install -y python3.11-venv` and try again.

## 3. Download the data and reward functions

Run this once per checkout. It fetches the ToolRL revision used by the experiment, including 3,920 training prompts, 80 test prompts, and the accuracy and format scorers.

```bash
mkdir -p .cache
git clone --depth 1 --filter=blob:none --no-checkout https://github.com/qiancheng0/ToolRL.git .cache/ToolRL
git -C .cache/ToolRL sparse-checkout set dataset/rlla_4k verl/utils/reward_score
git -C .cache/ToolRL fetch --depth 1 origin 8cee13ec0ca72f0461da372a93a6fd8140dbb840
git -C .cache/ToolRL checkout --detach FETCH_HEAD
```

The launcher downloads `Qwen/Qwen2.5-1.5B-Instruct` from Hugging Face on first use. If the compute node is offline, cache the model on shared storage before training or pass its local directory with `--student`.

## 4. Start W&B and launch the suite

```bash
wandb login
python suite.py --list
python suite.py --gpus 8 --output outputs-fp32
```

The preview lists the **nine student jobs**. The last command launches both teachers first and then the students in the order below. W&B logs to the `mopd` project by default. You can set `WANDB_ENTITY` and `WANDB_PROJECT` before launch to use your team and project. For an offline allocation, set `WANDB_MODE=offline` and sync the runs later.

| Order | Job | Training signal | Answers per update | Optimizer steps per job |
|---|---|---|---:|---:|
| 1 | Accuracy teacher | GDPO, 90% accuracy / 10% format | 1,024 | 150 |
| 2 | Format teacher | GDPO, 10% accuracy / 90% format | 1,024 | 150 |
| 3 | A | One random teacher, sampled reverse KL | 1,024 | 150 |
| 4–6 | B | One random teacher, full forward KL + GDPO | 64 / 256 / 1,024 | 2,400 / 600 / 150 |
| 7–9 | C | Both teachers, exact 50/50 mixture + GDPO | 64 / 256 / 1,024 | 2,400 / 600 / 150 |
| 10 | D | Both teachers, pooled top-16 target + GDPO | 1,024 | 150 |
| 11 | E | Same reverse-KL update as A, plus GDPO | 1,024 | 150 |

Each student starts from the original Qwen model and uses the same two frozen teachers. Each job samples **8 answers per prompt**, up to **1,024 new tokens per answer**, for **153,600 training answers**. Training uses AdamW at a constant **1e-6**, FP32 trainable weights and BF16 compute on H200s. The default training microbatch is one answer per GPU. Gradient accumulation reaches the global batch size in the table.

## 5. Find your results

After **each job**, open its W&B run for training curves, final accuracy reward, format pass rate and all 80 greedy test predictions. Locally, for example, `outputs-fp32/B-64/model/` holds that student and `outputs-fp32/B-64/metrics.json` holds its scores and compute usage.

After **all nine students**, open the `suite-comparison` W&B run or these files in `outputs-fp32/`:

- `results.csv` contains all nine student results.
- `accuracy_reward.png` and `format_pass_rate.png` compare B and C at each batch size.
- At batch 1,024, compare A with E for the effect of GDPO and C with D for the effect of top-16 pooling.

There is one training run per configuration. B/C results describe these trained checkpoints. Arms A–E use the same per-answer token average. D uses SMOPD’s pooled target with that shared reduction. [MOPD](https://arxiv.org/pdf/2606.30406) · [SMOPD](https://arxiv.org/pdf/2608.03092)

### Resume or run one job

**Resume an interrupted suite** by repeating the launch command from step 4 with the same options and output directory. The launcher skips completed jobs and resumes interrupted training from the latest saved checkpoint. Use a fresh directory if your old outputs came from the earlier BF16-weight implementation.

**Run only B-64 with the published teachers** (see step 6). Omit `--only B-64` to run all nine students. You can also pass local teacher directories or other Qwen-compatible Hugging Face model IDs.

```bash
python suite.py --gpus 8 --output outputs-one-job --only B-64 \
  --accuracy-teacher oldpilluwu/mopd-teacher-accuracy \
  --format-teacher oldpilluwu/mopd-teacher-format
```

## 6. Save the models to Hugging Face

The trained models from this suite are public on Hugging Face at [huggingface.co/oldpilluwu](https://huggingface.co/oldpilluwu):

| Job | Model ID |
|---|---|
| Accuracy teacher | `oldpilluwu/mopd-teacher-accuracy` |
| Format teacher | `oldpilluwu/mopd-teacher-format` |
| Students | `oldpilluwu/mopd-A-1024`, `mopd-B-64`, `mopd-B-256`, `mopd-B-1024`, `mopd-C-64`, `mopd-C-256`, `mopd-C-1024`, `mopd-D-1024`, `mopd-E-1024` |

Load any of them by ID. No token is needed:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
model = AutoModelForCausalLM.from_pretrained("oldpilluwu/mopd-B-64")
tokenizer = AutoTokenizer.from_pretrained("oldpilluwu/mopd-B-64")
```

**To upload your own run**, create a token with write access at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens). For a fine-grained token, tick *Write access to contents/settings of all repos under your personal namespace*. Then log in and upload each `model/` folder to its own repo. Answer `n` when asked to add the token to git credentials.

```bash
hf auth login
HF_USER=your-hf-username
for dir in outputs-fp32/*/model; do
  job=$(basename "$(dirname "$dir")")
  hf upload "$HF_USER/mopd-$job" "$dir" . --repo-type model
done
```

This uploads about 70 GB, so run it in tmux. If it stops, run the loop again and finished files are skipped. Repos are public; add `--private` to the `hf upload` line to keep new repos private. The `checkpoint-*` folders are only for resuming training and are not uploaded.

## Credits

The suite reuses [TRL](https://github.com/huggingface/trl/tree/v0.29.1) for training, [ToolRL](https://github.com/qiancheng0/ToolRL/tree/8cee13ec0ca72f0461da372a93a6fd8140dbb840) for data and rewards, and [logit-fusion](https://github.com/oldpilluwu/logit-fusion/blob/c0019bfcfaeecae946d8d292c6b7a2a22d95a55c/verl/verl/utils/logit_fusion.py) for teacher mixing and the sparse loss.

## 7. Evaluate on BFCL and API-Bank

From the project directory on the GPU node, run the published models from step 6 directly. The first command after activation downloads and verifies the benchmark data. The launcher then downloads each selected checkpoint into the Hugging Face cache and evaluates one model per GPU.

```bash
git pull --ff-only
source .venv/bin/activate
python benchmark_eval.py --prepare
torchrun --standalone --nproc-per-node=8 benchmark_eval.py --published --output benchmark-results
```

To compare just MOPD-style A and SMOPD-style D using the published checkpoints:

```bash
torchrun --standalone --nproc-per-node=2 benchmark_eval.py --published --output benchmark-results --runs A-1024 D-1024
```

- **BFCL-v4 AST** covers 2,501 prompts. Read `bfcl/ast` for the mean of the non-live and live AST scores, plus separate scores for each category. This corresponds to SMOPD Table 1's BFCL column.
- **API-Bank exact match** covers 399 level-1, 67 level-2 and 131 level-3 prompts. Read `api-bank/exact_micro` for the percentage of all 597 prompts with a matching tool name and full argument dictionary. Use **SMOPD Table 11** for the strict-score comparison. Table 1's API-Bank column includes semantic judging. [SMOPD evaluation protocol and tables](https://arxiv.org/pdf/2608.03092)

Both use greedy Transformers generation with up to 1,024 new tokens and deterministic local scoring. W&B gets a separate run per checkpoint and benchmark with scores and a prediction table. Your existing `WANDB_PROJECT` and `WANDB_ENTITY` settings apply. Local scores and per-category answers are under `benchmark-results/<run>/benchmarks/{bfcl,api-bank}/`. Scores are percentages. Rerunning reuses completed categories. Add `--benchmarks bfcl` or `--benchmarks api-bank` to select one benchmark, or lower `--batch-size` if a GPU runs out of memory.

If your training outputs are still on disk, use them directly with `torchrun --standalone --nproc-per-node=8 benchmark_eval.py --output outputs-fp32`. This evaluates every suite model saved under that directory and writes its benchmark results alongside it.

## Matched experiment

This reproduces SMOPD’s 1.5B tool-calling method and compares it with MOPD-style routing. Both students start from Qwen2.5-1.5B-Instruct, generate their own answers, and learn from the same frozen pair of teachers.

### Three seeds with the published teachers

On a fresh 8-H200 instance, complete steps 1–3 above on a volume with room for six students and their optimizer checkpoints. Open a persistent terminal session so the run survives closing JupyterLab:

```bash
tmux new -s matched
```

Inside tmux, from the project directory, run:

```bash
source .venv/bin/activate
export WANDB_BASE_URL=https://api.forge.coreweave.com
export WANDB_PROJECT=mopd
export WANDB_ENTITY=fawwazamin29-university-of-dhaka
export WANDB_RUN_GROUP=rlla-qwen2.5-1.5b-matched-3seeds
wandb login --host "$WANDB_BASE_URL"

python suite.py --experiment matched --gpus 8 --published-teachers \
  --seeds 42 43 44 --output rlla-qwen2.5-1.5b-matched-3seeds
```

The entity above comes from the W&B project example. If your existing `mopd` project is owned by a different team on Forge, use that team's entity. `--published-teachers` downloads the pinned [accuracy teacher](https://huggingface.co/oldpilluwu/mopd-teacher-accuracy) and [format teacher](https://huggingface.co/oldpilluwu/mopd-teacher-format) once and reuses them for all six students.

For **each seed**, the pooled student trains first on all eight GPUs, followed by the routed student on all eight. Both get the same prompt order for their seed. The suite then evaluates the pair on BFCL and API-Bank before advancing to the next seed. Each student also saves its 80 greedy RLLA predictions. To detach, press **Ctrl+B**, then **D**. Reattach with `tmux attach -t matched`. If the process stops, repeat the launch command with the same output directory to resume.

In W&B, open the group `rlla-qwen2.5-1.5b-matched-3seeds`. Training names look like `SMOPD pooled | 1024 answers | seed 42` and `MOPD-style routed | 1024 answers | seed 42`. Benchmark runs append `BFCL AST` or `API-Bank exact`. The final `Matched tool calling | 3 seeds | comparison` run includes a six-row results table and the mean and sample standard deviation for each method and their paired difference (routed minus pooled). The same tables are saved as `matched-results.csv` and `matched-summary.csv` in the output directory.

### Single seed or fresh teachers

From the activated environment on the GPU node, run:

```bash
python suite.py --experiment matched --gpus 8 --output outputs-matched
```

1. Train the accuracy teacher with 90% accuracy and 10% format reward. Train the format teacher with the weights reversed.
2. Train **smopd-1024**. Both teachers score each answer. At each token the trainer pools the two sets of 16 candidates, keeps the 16 highest weighted entries, and normalizes their probabilities.
3. Train **smopd-routed-1024**. For each answer a fair coin selects one teacher. Only that teacher scores the answer, supplying its normalized top 16 at each token. This uses MOPD’s routing idea with SMOPD’s forward KL and balanced GDPO anchor.
4. Each job saves its checkpoint and 80 greedy RLLA predictions. After both students finish, the suite evaluates them on BFCL-v4 AST and strict API-Bank in parallel, one student per GPU. All scores use deterministic rule-based grading.

To reuse your existing teachers and start directly with the students, use this launch command instead. Rerun the same command and output path to resume.

```bash
python suite.py --experiment matched --gpus 8 --output outputs-matched \
  --accuracy-teacher outputs-fp32/teacher-accuracy/model \
  --format-teacher outputs-fp32/teacher-format/model
```

| Setting | Value for both students |
|---|---|
| Optimizer updates | 150 |
| Batch per update | 128 prompts × 8 answers = 1,024 answers |
| Per GPU | 1 answer per training microbatch, 128 accumulation steps on 8 GPUs |
| Training generation | Temperature 1.0, top-p 1.0, up to 1,024 new tokens |
| Optimizer and precision | AdamW, constant learning rate 1e-6, FP32 trainable weights, BF16 compute |
| Student objective | Equal-weight accuracy/format GDPO + forward KL with coefficient 1 |
| KL reduction | Sum over valid tokens per answer, then average over answers (Eq. 7) |
| Evaluation | One greedy answer per prompt, up to 1,024 new tokens |

Pooling before the top-16 cutoff can keep different tokens from those kept by a single teacher. Even with many answers, the average routed target can therefore differ from the pooled target. The experiment measures how much that choice changes scores and teacher compute for these two checkpoints.

Open `outputs-matched/matched-results.csv` or the **matched-comparison** run in W&B. Compare `rlla_mean` (accuracy reward plus format pass fraction), `bfcl/ast` (%), and `api-bank/exact_micro` (%). Then compare `teacher_scored_tokens` and `training_gpu_hours` for cost. The training runs log the token-summed distillation loss under `train/loss/distillation` and the per-token KL under `train/kl/pooled_forward`. Each benchmark run includes per-prompt predictions.

For reference, the paper reports **2.740 RLLA**, **70.7% BFCL AST**, and **65.66% strict API-Bank** for the 1.5B SMOPD student. This reproduction uses TRL and Transformers on H200s. The authors used verl and H100s. Table 5 omits the RLLA training batch size and sampling temperature, so those two settings follow this project’s original suite. Each student runs once. [SMOPD, Eqs. 6–9 and Tables 1, 5 and 11](https://arxiv.org/html/2608.03092v1)
## Follow-up experiment on the existing pod

The question is whether sampling one teacher per answer recovers the update from the exact weighted average of the teachers’ individual top-16 distributions, and what changes when SMOPD applies its final top-16 cutoff.

Open a new tmux session with `tmux new -s mopd-followup`. Inside it, run the following from the pod holding the completed matched runs. Keep the seed-42 pooled model, the six run manifests and the six students’ RLLA, BFCL and API-Bank metrics on disk. The command uses the existing Python environment, ToolRL checkout and cached published teachers.

```bash
cd /workspace/mopd
git pull --ff-only
source .venv/bin/activate
export WANDB_BASE_URL=https://api.forge.coreweave.com
export WANDB_ENTITY=fawwazamin29-university-of-dhaka
export WANDB_PROJECT=mopd
export WANDB_RUN_GROUP=rlla-qwen2.5-1.5b-routing-followup

python suite.py --experiment followup --gpus 8 --seeds 42 43 44 \
  --output rlla-qwen2.5-1.5b-matched-3seeds
```

Use the entity that owns your existing project. The output argument points to the **previous** run directory so the final comparison can reuse those six results. Detach with Ctrl+B then D. Reattach with `tmux attach -t mopd-followup`. Repeating the same launch resumes from completed prompt groups, saved training checkpoints and completed benchmark categories.

**1. Frozen gradient comparison.** The seed-42 pooled checkpoint generates 8 sampled answers for each of 128 randomly selected RLLA training prompts. The checkpoint stays fixed. Both teachers score the same 1,024 answers once. The script saves token IDs, teacher top-16 scores and gradients per prompt. For each batch size (64, 256 and 1,024 answers), it samples whole prompt groups and repeats the routing draw 128 times. One coin selects a teacher for a whole answer. It tests both 50/50 and 80/20 accuracy/format weights using the same answers.

The figure shows the root-mean-square difference between token-summed, answer-averaged distillation gradients. Each difference uses the same student and the same answers, so the shared GDPO term cancels. The probe differentiates through all student parameters in FP32 and uses one shared 2,048-dimensional signed hash projection to estimate gradient norms. It also plots the predicted routing error from the measured teacher-gradient differences. The prediction is that routed-to-exact error falls roughly by half when batch size quadruples. A persistent exact-to-pooled gap measures the effect of the cutoff at this checkpoint. The checkpoints’ final benchmark scores answer a separate question.

**2. Three exact-average students.** Each teacher first normalizes its own top 16. The target averages those distributions 50/50, retaining up to 32 distinct tokens and adding the mass of duplicates. Each new student starts from the original Qwen2.5-1.5B-Instruct and trains for 150 steps with the same seed, prompt order, 1,024 answers per update, token-summed forward KL and balanced GDPO anchor as its earlier pair. Each seed runs the 80-prompt RLLA evaluation, BFCL AST and strict API-Bank. All eight GPUs train one student at a time. The external benchmark launcher uses one GPU for that seed’s new checkpoint.

**3. Read the results.** Open `Teacher routing | frozen gradient comparison` and `Teacher routing | three-way benchmark comparison` in W&B. Local files under the previous run directory:

- `followup/gradient/gradient-gaps.png`, `gradient-summary.csv` and `routing-draws.csv` (all three in the gradient folder).
- `followup/matched-results.csv` contains all nine students. `followup/matched-summary.csv` gives per-method results and paired differences across seeds. Routed minus exact estimates the effect of routing. Exact minus pooled estimates the effect of the final cutoff.
- `followup/primary-bfcl.csv` evaluates a practical margin chosen for this follow-up: ±1 BFCL AST percentage point for routed minus exact. With three seeds, the report uses a paired 90% t interval (2 degrees of freedom). Practical equivalence is supported only if the whole interval lies inside the margin. The interval describes variation across training seeds on this benchmark. A wide interval leaves the question open.

The second model or task is a later replication after reviewing these results. The launch above runs the tool-calling study only.

### Separate normalization from the final cutoff

On the pod containing the saved gradient probe, run the CPU analysis from the activated environment:

```bash
python target_analysis.py rlla-qwen2.5-1.5b-matched-3seeds/followup/gradient
```

It reads the original `prompt-*.pt` files, reuses the recorded 50/50 and 80/20 weights, and saves `target-analysis/summary.csv` and `per-answer.csv` inside the gradient directory. It also logs the tables to W&B when enabled. The downloaded follow-up summary archive omits the prompt shards.

The analysis compares A (normalize each teacher separately and mix), B (mix the raw top-16 entries and normalize all 32 together), and C (keep the strongest 16 mixed entries and normalize). Total variation measures the fraction of probability moved between vocabulary tokens after combining duplicate IDs. A→B measures normalization and B→C measures the cutoff. These distances need not add to A→C. A positive `cutoff_minus_normalization_tv` means the cutoff moved more probability on average. The 95% bootstrap interval resamples whole prompts and the means weight each generated token equally. The report also records how often entries tied at the cutoff, where CPU and GPU top-16 selections can differ. These are changes to the teacher targets on the saved answers. Attributing benchmark scores to either step would require training B.
