# Run the MOPD experiment on 8 H200s

The main question is whether training with one randomly selected teacher per answer (B) matches training with both teachers (C) as the batch grows. One command trains the accuracy teacher, then the format teacher, then nine independent students. Each job uses all eight GPUs.

## 1. Put the project on the GPU host

If the project is already on your cluster, open its directory and go to step 2. To copy it from this Windows workspace, run the following in **PowerShell**. Replace `YOUR_USER@YOUR_HOST` with your SSH destination.

```powershell
cd C:\Users\fawwa\projects\mopd
ssh YOUR_USER@YOUR_HOST "mkdir -p ~/mopd"
scp -r suite.py train.py trainer.py rlla.py tracking.py report.py requirements.txt README.md vendor YOUR_USER@YOUR_HOST:~/mopd/
```

Run the remaining commands in **Bash on Linux**. For training, use a single node with eight H200s allocated to your session. The examples assume the project is in `~/mopd`.

## 2. Create the Python environment

This example uses Python 3.12 and a CUDA 12.8 build of PyTorch. If your cluster requires another CUDA build, use the matching PyTorch 2.10.0 wheel. [Official PyTorch install commands](https://pytorch.org/get-started/previous-versions/#v2100)

```bash
cd ~/mopd
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c "import torch; print('Visible GPUs:', torch.cuda.device_count())"
```

On the training node the last command should print `Visible GPUs: 8`. In each new shell, return to the project directory and run `source .venv/bin/activate`.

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

There is one training run per configuration. B/C results describe these trained checkpoints. All arms use the same per-answer token average. D uses SMOPD’s pooled target with that shared reduction. [MOPD](https://arxiv.org/pdf/2606.30406) · [SMOPD](https://arxiv.org/pdf/2608.03092)

### Resume or run one job

**Resume an interrupted suite** by repeating the launch command from step 4 with the same options and output directory. The launcher skips completed jobs and resumes interrupted training from the latest saved checkpoint. Use a fresh directory if your old outputs came from the earlier BF16-weight implementation.

**Run only B-64 with existing teachers** by replacing the two paths below with your Qwen-compatible teacher directories or Hugging Face model IDs. Omit `--only B-64` to run all nine students with those teachers.

```bash
python suite.py --gpus 8 --output outputs-one-job --only B-64 \
  --accuracy-teacher /path/to/accuracy-teacher \
  --format-teacher /path/to/format-teacher
```

The suite reuses [TRL](https://github.com/huggingface/trl/tree/v0.29.1) for training, [ToolRL](https://github.com/qiancheng0/ToolRL/tree/8cee13ec0ca72f0461da372a93a6fd8140dbb840) for data and rewards, and [logit-fusion](https://github.com/oldpilluwu/logit-fusion/blob/c0019bfcfaeecae946d8d292c6b7a2a22d95a55c/verl/verl/utils/logit_fusion.py) for teacher mixing and the sparse loss.
