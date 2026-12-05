"""On-policy distillation on top of TRL's GRPO rollout and reward pipeline."""

import torch
from trl import GRPOTrainer
from trl.experimental.gkd import GKDTrainer
from trl.trainer.utils import selective_log_softmax

from suite import ADVANTAGE_CLIP, FUSION_MODE, REVERSE_KL_ARMS
from vendor.logit_fusion import TeacherFusion, forward_kl_topk_loss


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


class DistillTrainer(GRPOTrainer):
    def __init__(self, *args, arm, teachers, generation_chunk, accuracy_weight=0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.arm = arm
        self.teachers = teachers
        self.generation_chunk = generation_chunk
        self.teacher_weights = (accuracy_weight, 1 - accuracy_weight)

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
        if self.arm in (*REVERSE_KL_ARMS, "B"):
            rng = torch.Generator().manual_seed(
                317 + self.state.global_step * self.accelerator.num_processes + self.accelerator.process_index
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
    def _teacher_target(self, ids, mask, answers, routes):
        length = answers.shape[1]
        batch_size = len(ids)
        if routes is not None:
            target = None
            for teacher_id, teacher in enumerate(self.teachers):
                rows = torch.where(routes == teacher_id)[0]
                if not len(rows):
                    continue
                logits = completion_logits(teacher, ids[rows], mask[rows], length)
                if self.arm in REVERSE_KL_ARMS:
                    value = selective_log_softmax(logits, answers[rows])
                else:
                    value = logits
                if target is None:
                    target = value.new_empty((batch_size, *value.shape[1:]))
                target[rows] = value
            return target

        if self.arm in FUSION_MODE:
            fusion = TeacherFusion(FUSION_MODE[self.arm])
            for teacher, weight in zip(self.teachers, self.teacher_weights, strict=True):
                logits = completion_logits(teacher, ids, mask, length)
                fusion.add(logits, weight=weight)
            if self.arm == "F":
                # Unnormalized log-scores; the forward KL applies the softmax.
                return fusion.result()
            # q_mix - q_format = w_accuracy * (q_accuracy - q_format). Compute the
            # conditional variance of the per-token forward-KL *logit* gradient,
            # w_accuracy * w_format * |q_accuracy - q_format|^2.
            flat_mix = fusion.result().reshape(-1, logits.size(-1))
            flat_format = logits.reshape_as(flat_mix)
            parts = []
            for mix, fmt in zip(flat_mix.split(32), flat_format.split(32), strict=True):
                parts.append((mix.exp() - fmt.softmax(-1)).square().sum(-1))
            w_accuracy, w_format = self.teacher_weights
            variance = torch.cat(parts).reshape_as(answers) * (w_format / w_accuracy)
            valid = mask[:, -length:]
            mean_variance = ((variance * valid).sum(-1) / valid.sum(-1).clamp_min(1)).mean()
            self._metrics["train"]["teachers/token_logit_routing_variance"].append(
                self.accelerator.reduce(mean_variance, reduction="mean").item()
            )
            return fusion.result()

        candidates = []
        for teacher in self.teachers:
            logits = completion_logits(teacher, ids, mask, length)
            values, tokens = logits.topk(16)
            candidates.append((values - logits.logsumexp(dim=-1, keepdim=True), tokens))
        return pooled_target(candidates)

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
        target = self._teacher_target(ids, attention, answers, inputs.get("route"))
        if self.arm == "A":
            logits = completion_logits(model, ids, attention, c_len)
            anchor = 0
        else:
            # Keep the logits from TRL's ordinary clipped policy loss. Both terms then
            # share a single student forward/backward, including in distributed training.
            captured = []
            def keep_logits(module, args, output):
                captured.append(output.logits[:, :-1, :][:, -c_len:].float())

            trimmed = dict(inputs, prompt_ids=inputs["prompt_ids"][:, -p_len:],
                           prompt_mask=inputs["prompt_mask"][:, -p_len:],
                           completion_ids=answers, completion_mask=mask)
            with model.register_forward_hook(keep_logits):
                anchor = super()._compute_loss(model, trimmed)
            logits, = captured
        if self.arm in REVERSE_KL_ARMS:
            sampled = selective_log_softmax(logits, answers)
            token_kl = sampled.detach() - target
            advantage = (-token_kl).clamp(-ADVANTAGE_CLIP, ADVANTAGE_CLIP)
            token_loss = -advantage * sampled
            metric = "kl/sampled_reverse"
        elif self.arm == "D":
            tokens, mass = target
            selected = logits.gather(-1, tokens) - logits.logsumexp(-1, keepdim=True)
            token_loss, _ = forward_kl_topk_loss(selected, mass)
            # Entropy is defined over vocabulary IDs. Add weights of duplicate
            # candidates before taking their log, while retaining the training CE.
            same_id = tokens.unsqueeze(-1) == tokens.unsqueeze(-2)
            token_mass = (same_id * mass.unsqueeze(-2)).sum(-1)
            token_kl = token_loss.detach() + torch.xlogy(mass, token_mass).sum(-1)
            metric = "kl/pooled_forward"
        else:
            token_loss = GKDTrainer.generalized_jsd_loss(
                logits, target, beta=0, reduction="none"
            ).sum(-1)
            token_kl = token_loss.detach()
            metric = "kl/forward"
        lengths = mask.sum(-1).clamp_min(1)
        per_answer = (token_loss * mask).sum(-1) / lengths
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
