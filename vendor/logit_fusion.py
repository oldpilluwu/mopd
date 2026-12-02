# Copyright 2026 logit-fusion authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Extracted unchanged from oldpilluwu/logit-fusion c0019bfc.
import torch
import torch.nn.functional as F

FUSION_MODES = ("logit", "mixture")


class TeacherFusion:
    """Accumulate teachers one at a time, so only one teacher's logits must be in memory at once.

    Usage:
        fusion = TeacherFusion("logit")
        for logits, w, tau in teachers:
            fusion.add(logits, w, tau)
        fused = fusion.result()  # float32, same shape as the logits
    """

    def __init__(self, mode: str, chunk_size: int = 1024):
        if mode not in FUSION_MODES:
            raise ValueError(f"fusion mode must be one of {FUSION_MODES}, got {mode!r}")
        self.mode = mode
        self.chunk_size = chunk_size
        self._out: torch.Tensor | None = None

    @torch.no_grad()
    def add(self, logits: torch.Tensor, weight: float, temperature: float = 1.0) -> None:
        if weight < 0:
            raise ValueError(f"teacher weights must be non-negative, got {weight}")
        if self._out is None:
            fill = 0.0 if self.mode == "logit" else float("-inf")
            self._out = torch.full(logits.shape, fill, dtype=torch.float32, device=logits.device)
        elif self._out.shape != logits.shape:
            raise ValueError(f"teacher logits shapes differ: {tuple(self._out.shape)} vs {tuple(logits.shape)}")
        if weight == 0:
            return
        vocab = logits.shape[-1]
        flat_in, flat_out = logits.reshape(-1, vocab), self._out.view(-1, vocab)
        log_w = torch.log(torch.tensor(float(weight)))
        for start in range(0, flat_in.shape[0], self.chunk_size):
            rows = slice(start, start + self.chunk_size)
            log_p = F.log_softmax(flat_in[rows].float() / temperature, dim=-1)
            if self.mode == "logit":
                flat_out[rows].add_(log_p, alpha=float(weight))
            else:
                flat_out[rows] = torch.logaddexp(flat_out[rows], log_p + log_w.to(log_p.device))

    def result(self) -> torch.Tensor:
        if self._out is None:
            raise RuntimeError("no teacher was added")
        return self._out


def forward_kl_topk_loss(
    student_log_probs: torch.Tensor,
    teacher_probs: torch.Tensor,
    renormalize_student: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token forward-KL distillation loss on the teacher's top-k support.

    Args:
        student_log_probs: (B, T, K) student log-probs (full-vocabulary normalized) on the teacher's
            top-k ids, with gradient.
        teacher_probs: (B, T, K) detached target weights (see topk_teacher_probs). Zero rows
            (masked positions) contribute nothing.
        renormalize_student: also renormalize the student over the k ids. False gives the
            gradient -sum_k p_T(k) grad log pi(k), which also pulls mass onto the support. Note that
            the centered top-k reverse KL renormalizes both distributions, so only True compares the
            two KL directions on matched support (with top_k_strategy=only_tch for the reverse KL).

    Returns:
        loss (B, T): -sum_k p_T(k) log pi(k) (+ mass * logsumexp_k log pi when renormalizing),
            whose gradient is the forward-KL gradient.
        kl (B, T): detached sum_k p_T(k) (log p_T(k) - log pi(k)) for logging.
    """
    if student_log_probs.shape != teacher_probs.shape:
        raise ValueError(f"shape mismatch: {tuple(student_log_probs.shape)} vs {tuple(teacher_probs.shape)}")
    p = teacher_probs.detach().to(student_log_probs.dtype)
    log_q = student_log_probs
    if renormalize_student:
        log_q = log_q - torch.logsumexp(log_q, dim=-1, keepdim=True)
    loss = -(p * log_q).sum(dim=-1)
    kl = (torch.xlogy(p, p) - p * log_q.detach()).sum(dim=-1)
    return loss, kl.detach()
