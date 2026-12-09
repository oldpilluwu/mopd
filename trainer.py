"""On-policy distillation on top of TRL's GRPO rollout and reward pipeline."""

import torch
from trl import GRPOTrainer
from trl.experimental.gkd import GKDTrainer
from trl.trainer.utils import selective_log_softmax

from suite import ADVANTAGE_CLIP, D_STYLE_CELLS, EXACT_ARM, FOLLOWUP_CELLS, REVERSE_KL_ARMS, STUDENT_TOPK_CELLS
from vendor.logit_fusion import TeacherFusion, forward_kl_topk_loss

ROUTED_TOPK_ARMS = ("smopd-routed", "D-routed")


def completion_logits(model, ids, mask, length):
    positions = (mask.long().cumsum(-1) - 1).clamp_min(0)
    # The last prompt token predicts the first completion token.
    logits = model(input_ids=ids, attention_mask=mask, position_ids=positions,
                   logits_to_keep=length + 1, use_cache=False).logits
    return logits[:, :-1].float()


def pooled_target(candidates, k=16):
    # With equal teacher weights, the common log(0.5) cancels in ranking and normalization.
    scores, ids = (torch.cat(parts, dim=-1) for parts in zip(*candidates, strict=True))
    values, selected = scores.topk(k)
    ids = ids.gather(-1, selected)
    # Repeated IDs contribute additively in the upstream cross-entropy loss.
    return ids, values.softmax(-1)


def top_candidates(logits):
    values, tokens = logits.topk(16)
    return values - logits.logsumexp(dim=-1, keepdim=True), tokens


def exact_target(candidates, accuracy_weight=0.5):
    (a, a_ids), (f, f_ids) = candidates
    return (torch.cat((a_ids, f_ids), dim=-1),
            torch.cat((accuracy_weight * a.softmax(-1), (1 - accuracy_weight) * f.softmax(-1)), dim=-1))


class DistillTrainer(GRPOTrainer):
    def __init__(self, *args, arm, teachers, generation_chunk, **kwargs):
        super().__init__(*args, **kwargs)
        self.arm = arm
        self.teachers = teachers
        self.generation_chunk = generation_chunk

    def _generate_single_turn(self, prompt_ids, images, multimodal_fields):
        # Bound decoding KV-cache memory independently of the global GDPO group batch.
        answers = []
        for start in range(0, len(prompt_ids), self.generation_chunk):
            chunk = prompt_ids[start:start + self.generation_chunk]
            with self.accelerator.autocast():
                ids, _, _ = super()._generate_single_turn(chunk, None, {})
            answers.extend(ids)
        return answers, None, {}

    def _generate_and_score_completions(self, inputs):
        batch = super()._generate_and_score_completions(inputs)
        if self.arm in (*REVERSE_KL_ARMS, "B", *ROUTED_TOPK_ARMS, "reverse-routed"):
            rng = torch.Generator().manual_seed(
                (317 + (self.args.seed - 42) * 1_000_003 + self.state.global_step * self.accelerator.num_processes
                 + self.accelerator.process_index) % 2**32
            )
            batch["route"] = torch.randint(2, (len(inputs),), generator=rng).to(batch["prompt_ids"].device)
            format_fraction = self.accelerator.reduce(batch["route"].float().mean(), reduction="mean")
            self._metrics["train"]["routing/format_teacher_fraction"].append(format_fraction.item())
        if self.teachers:
            count = 1 if "route" in batch else 2
            tokens = batch["completion_mask"].sum() * count
            self._metrics["train"]["teacher_scored_tokens"].append(
                self.accelerator.reduce(tokens, reduction="sum").item()
            )
        return batch

    @torch.no_grad()
    def _teacher_target(self, ids, mask, answers, routes, student_tokens=None):
        length = answers.shape[1]
        batch_size = len(ids)
        if routes is not None:
            target = None
            sparse_ids = None
            for teacher_id, teacher in enumerate(self.teachers):
                rows = torch.where(routes == teacher_id)[0]
                if not len(rows):
                    continue
                logits = completion_logits(teacher, ids[rows], mask[rows], length)
                if student_tokens is not None:
                    value = logits.gather(-1, student_tokens[rows]).log_softmax(-1)
                elif self.arm in ROUTED_TOPK_ARMS:
                    scores, tokens = top_candidates(logits)
                    value = scores.softmax(-1)
                    if sparse_ids is None:
                        sparse_ids = tokens.new_empty((batch_size, *tokens.shape[1:]))
                    sparse_ids[rows] = tokens
                elif self.arm in REVERSE_KL_ARMS:
                    value = selective_log_softmax(logits, answers[rows])
                else:
                    value = logits
                if target is None:
                    target = value.new_empty((batch_size, *value.shape[1:]))
                target[rows] = value
            return (sparse_ids, target) if sparse_ids is not None else target

        if student_tokens is not None:
            mixture = TeacherFusion("mixture")
            for teacher in self.teachers:
                logits = completion_logits(teacher, ids, mask, length)
                mixture.add(logits.gather(-1, student_tokens), weight=0.5)
                del logits
            return mixture.result()

        if self.arm == "C":
            mixture = TeacherFusion("mixture")
            for teacher in self.teachers:
                logits = completion_logits(teacher, ids, mask, length)
                mixture.add(logits, weight=0.5)
            # q_mix - q_format = (q_accuracy - q_format) / 2. Compute the
            # conditional variance of the per-token forward-KL *logit* gradient.
            flat_mix = mixture.result().reshape(-1, logits.size(-1))
            flat_format = logits.reshape_as(flat_mix)
            parts = []
            for mix, fmt in zip(flat_mix.split(32), flat_format.split(32), strict=True):
                parts.append((mix.exp() - fmt.softmax(-1)).square().sum(-1))
            variance = torch.cat(parts).reshape_as(answers)
            valid = mask[:, -length:]
            mean_variance = ((variance * valid).sum(-1) / valid.sum(-1).clamp_min(1)).mean()
            self._metrics["train"]["teachers/token_logit_routing_variance"].append(
                self.accelerator.reduce(mean_variance, reduction="mean").item()
            )
            return mixture.result()

        candidates = []
        for teacher in self.teachers:
            logits = completion_logits(teacher, ids, mask, length)
            candidates.append(top_candidates(logits))
            del logits
        return exact_target(candidates) if self.arm == EXACT_ARM else pooled_target(candidates)

    def _compute_loss(self, model, inputs):
        if not self.teachers:
            return super()._compute_loss(model, inputs)

        # Remove padding introduced by the longest prompts/responses in the global generation batch.
        p_len = int(inputs["prompt_mask"].sum(-1).max())
        c_len = int(inputs["completion_mask"].sum(-1).max())
        answers = inputs["completion_ids"][:, :c_len]
        mask = inputs["completion_mask"][:, :c_len]
        ids = torch.cat((inputs["prompt_ids"][:, -p_len:], answers), dim=1)
        attention = torch.cat((inputs["prompt_mask"][:, -p_len:], mask), dim=1)
        student_topk = self.arm in STUDENT_TOPK_CELLS
        if not student_topk:
            target = self._teacher_target(ids, attention, answers, inputs.get("route"))
        if self.arm == "A":
            logits = completion_logits(model, ids, attention, c_len)
            anchor = 0
        else:
            # Keep the logits from TRL's ordinary clipped policy loss. Both terms then
            # share a single student forward/backward, including in distributed training.
            captured = []
            def keep_logits(module, args, output):
                scores = output.logits[:, :-1, :][:, -c_len:]
                captured.append(scores.topk(16) if student_topk else scores.float())

            trimmed = dict(inputs, prompt_ids=inputs["prompt_ids"][:, -p_len:],
                           prompt_mask=inputs["prompt_mask"][:, -p_len:],
                           completion_ids=answers, completion_mask=mask)
            with model.register_forward_hook(keep_logits):
                anchor = super()._compute_loss(model, trimmed)
            logits, = captured
        if student_topk:
            values, tokens = logits
            log_student = values.float().log_softmax(-1)
            routes = inputs["route"] if self.arm == "reverse-routed" else None
            log_teacher = self._teacher_target(ids, attention, answers, routes, tokens)
            token_loss = (log_student.exp() * (log_student - log_teacher)).sum(-1)
            token_kl = token_loss.detach()
            metric = "kl/student_top16_reverse"
        elif self.arm in REVERSE_KL_ARMS:
            sampled = selective_log_softmax(logits, answers)
            token_kl = sampled.detach() - target
            advantage = (-token_kl).clamp(-ADVANTAGE_CLIP, ADVANTAGE_CLIP)
            token_loss = -advantage * sampled
            metric = "kl/sampled_reverse"
        elif self.arm in D_STYLE_CELLS or self.arm in FOLLOWUP_CELLS:
            tokens, mass = target
            selected = logits.gather(-1, tokens) - logits.logsumexp(-1, keepdim=True)
            token_loss, _ = forward_kl_topk_loss(selected, mass)
            # Entropy is defined over vocabulary IDs. Add weights of duplicate
            # candidates before taking their log.
            same_id = tokens.unsqueeze(-1) == tokens.unsqueeze(-2)
            token_mass = (same_id * mass.unsqueeze(-2)).sum(-1)
            neg_entropy = torch.xlogy(mass, token_mass).sum(-1)
            token_kl = token_loss.detach() + neg_entropy
            if self.arm in FOLLOWUP_CELLS:
                token_loss = token_loss + neg_entropy
            metric = "kl/exact_average_forward" if self.arm == EXACT_ARM else "kl/pooled_forward"
        else:
            token_loss = GKDTrainer.generalized_jsd_loss(
                logits, target, beta=0, reduction="none"
            ).sum(-1)
            token_kl = token_loss.detach()
            metric = "kl/forward"
        lengths = mask.sum(-1).clamp_min(1)
        per_answer = (token_loss * mask).sum(-1)
        if self.arm not in FOLLOWUP_CELLS:
            per_answer = per_answer / lengths
        distill_loss = per_answer.mean()
        # TRL already divides its anchor by the accumulation count. Log the unscaled
        # objective components so their magnitudes are comparable across batch sizes.
        accumulation = self.current_gradient_accumulation_steps
        kl = ((token_kl * mask).sum(-1) / lengths).mean()
        components = torch.stack((distill_loss.detach(), torch.as_tensor(anchor, device=mask.device).detach() * accumulation, kl))
        distill, gdpo, kl_value = self.accelerator.reduce(components, reduction="mean").tolist()
        self._metrics["train"][metric].append(kl_value)
        self._metrics["train"]["loss/distillation"].append(distill)
        if self.arm != "A":
            self._metrics["train"]["loss/gdpo_anchor"].append(gdpo)
        return anchor + distill_loss / accumulation
