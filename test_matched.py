"""Regression checks for the two matched distillation objectives."""

from collections import defaultdict
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from trl import GRPOTrainer

from trainer import DistillTrainer, exact_target, top_candidates
from gradient_probe import differences


class MatchedExperimentTest(unittest.TestCase):
    def test_reverse_kl_on_student_support(self):
        rng = torch.Generator().manual_seed(7)
        scores = torch.randn(3, 4, 32, generator=rng, requires_grad=True)
        teachers = torch.randn(2, 3, 3, 32, generator=rng, requires_grad=True)
        mask = torch.tensor([[1, 0, 0], [1, 1, 0], [1, 1, 1]])
        inputs = dict(prompt_ids=torch.arange(3)[:, None], prompt_mask=torch.ones(3, 1, dtype=torch.long),
                      completion_ids=torch.zeros_like(mask), completion_mask=mask)

        class Student(torch.nn.Module):
            def forward(self):
                return SimpleNamespace(logits=scores)

        def anchor(model, batch):
            model()
            return scores.new_tensor(0.25)

        for routes in (None, torch.tensor([1, 0, 1]), torch.tensor([0, 0, 0])):
            trainer = object.__new__(DistillTrainer)
            trainer.arm = "reverse-mixture" if routes is None else "reverse-routed"
            trainer.teachers = [0, 1]
            trainer.current_gradient_accumulation_steps = 4
            trainer._metrics = {"train": defaultdict(list)}
            trainer.accelerator = SimpleNamespace(reduce=lambda x, reduction: x)
            calls = []

            def score(teacher, ids, attention, length):
                rows = ids[:, 0]
                calls.append((teacher, rows.tolist()))
                return teachers[teacher, rows]

            with patch("trainer.completion_logits", side_effect=score), patch.object(GRPOTrainer, "_compute_loss", side_effect=anchor):
                actual = trainer._compute_loss(Student(), dict(inputs, route=routes))
            # Independent full-vocabulary reference. Keep the same student-selected
            # tokens and explicitly renormalize each distribution on that support.
            student = scores[:, :-1]
            support = student.detach() >= student.detach().sort(descending=True).values[..., 15:16]
            p = student.softmax(-1) * support
            p = p / p.sum(-1, keepdim=True)
            q = teachers.detach().softmax(-1) * support
            q = q / q.sum(-1, keepdim=True)
            target = q.mean(0) if routes is None else q[routes, torch.arange(3)]
            log_ratio = p.masked_fill(~support, 1).log() - target.masked_fill(~support, 1).log()
            kl = (p * log_ratio).sum(-1)
            expected = 0.25 + ((kl * mask).sum(-1) / mask.sum(-1)).mean() / 4
            torch.testing.assert_close(actual, expected)
            grad, teacher_grad = torch.autograd.grad(actual, (scores, teachers), allow_unused=True)
            torch.testing.assert_close(grad, torch.autograd.grad(expected, scores)[0])
            self.assertIsNone(teacher_grad)
            expected_rows = [list(range(3)) if routes is None else torch.where(routes == i)[0].tolist() for i in (0, 1)]
            self.assertEqual(calls, [(i, rows) for i, rows in enumerate(expected_rows) if rows])

    def test_gradient_differences_match_dense_kl_at_both_mixture_weights(self):
        rng = torch.Generator().manual_seed(81)
        student = torch.randn((3, 40), generator=rng, requires_grad=True)
        teachers = [torch.randn((3, 40), generator=rng) for _ in range(2)]
        candidates = [top_candidates(t) for t in teachers]
        observed = differences(student, candidates)
        full = [t.softmax(-1) for t in teachers]
        top = [p * (p >= p.topk(16).values[:, -1:]) for p in full]
        probability = [p / p.sum(-1, keepdim=True) for p in top]
        # For the token-summed forward KL dL/dlogits = p_student - q_teacher.
        torch.testing.assert_close(torch.autograd.grad(observed[0], student)[0], probability[1] - probability[0])
        for i, weight in enumerate((0.5, 0.8), start=1):
            exact = weight * probability[0] + (1-weight) * probability[1]
            tokens, mass = exact_target(candidates, weight)
            torch.testing.assert_close(torch.zeros_like(exact).scatter_add_(-1, tokens, mass), exact)
            joined = torch.cat((weight * top[0], (1-weight) * top[1]), -1)
            scores, ids = joined.topk(16)
            pooled = torch.zeros_like(exact).scatter_add_(-1, ids % 40, scores / scores.sum(-1, keepdim=True))
            torch.testing.assert_close(torch.autograd.grad(observed[i], student)[0], pooled - exact)

    def test_pooled_target_ranks_teacher_probabilities_before_merging_duplicates(self):
        trainer = SimpleNamespace(arm="smopd", teachers=[0, 1])
        ids = torch.zeros(1, 1, dtype=torch.long)
        first = torch.linspace(3, -2, 32)
        second = first.roll(3) * 2 + 20
        with patch("trainer.completion_logits", side_effect=[t.view(1, 1, -1) for t in (first, second)]):
            tokens, mass = DistillTrainer._teacher_target(trainer, ids, ids, ids, None)
        entries = [(weight.item(), token) for logits in (first, second)
                   for token, weight in enumerate(logits.softmax(-1))]
        best = sorted(entries, reverse=True)[:16]
        self.assertLess(len(set(token for _, token in best)), 16)
        self.assertEqual(tokens.flatten().tolist(), [token for _, token in best])
        weights = torch.tensor([weight for weight, _ in best])
        torch.testing.assert_close(mass.flatten(), weights / weights.sum())

    def test_routed_teacher_only_scores_assigned_answers(self):
        ids = torch.arange(3).reshape(-1, 1)
        answers = torch.zeros(3, 2, dtype=torch.long)
        calls = []

        def score(teacher, selected, mask, length):
            calls.append((teacher, selected.flatten().tolist()))
            logits = torch.arange(32).float() * (1 if teacher == 0 else -1)
            return logits.expand(len(selected), length, -1)

        for arm in ("smopd-routed", "D-routed"):
            for routes in (torch.tensor([1, 0, 1]), torch.tensor([0, 0, 0])):
                trainer = SimpleNamespace(arm=arm, teachers=[0, 1])
                calls.clear()
                with patch("trainer.completion_logits", side_effect=score):
                    tokens, mass = DistillTrainer._teacher_target(trainer, ids, ids, answers, routes)
                expected = [(i, torch.where(routes == i)[0].tolist()) for i in (0, 1) if (routes == i).any()]
                self.assertEqual(calls, expected)
                for row, teacher in enumerate(routes.tolist()):
                    top = torch.arange(31, 15, -1) if teacher == 0 else torch.arange(16)
                    torch.testing.assert_close(tokens[row], top.expand(2, -1))
                    torch.testing.assert_close(mass[row], (-torch.arange(16).float()).softmax(0).expand(2, -1))

    def test_masked_losses_and_gradients_match_dense_targets(self):
        class Student(torch.nn.Module):
            def forward(self):
                return SimpleNamespace(logits=logits)

        inputs = dict(prompt_ids=torch.ones(2, 1), prompt_mask=torch.ones(2, 1),
                      completion_ids=torch.zeros(2, 3), completion_mask=torch.tensor([[1, 0, 0], [1, 1, 1]]))
        for arm in ("smopd", "smopd-routed", "exact-average", "D", "D-routed"):
            logits = torch.linspace(-1, 1, 40).reshape(2, 4, 5).requires_grad_()
            ids = torch.tensor([0, 0 if arm in ("smopd", "D") else 2, 4]).expand(2, 3, -1)
            mass = torch.tensor([0.2, 0.3, 0.5]).expand_as(ids)
            trainer = object.__new__(DistillTrainer)
            trainer.teachers = [0, 1]
            trainer.arm = arm
            trainer.current_gradient_accumulation_steps = 4
            trainer._metrics = {"train": defaultdict(list)}
            trainer.accelerator = SimpleNamespace(reduce=lambda x, reduction: x)
            trainer._teacher_target = lambda *args: (ids, mass)

            def anchor(model, batch):
                model()
                return logits.new_tensor(0.25)

            with patch.object(GRPOTrainer, "_compute_loss", side_effect=anchor):
                actual = trainer._compute_loss(Student(), inputs)
            q = torch.zeros_like(logits[:, :-1]).scatter_add_(-1, ids, mass)
            kl = (torch.xlogy(q, q) - q * logits[:, :-1].log_softmax(-1)).sum(-1)
            expected = 0.25 + (kl * inputs["completion_mask"]).sum(-1).mean() / 4
            if arm in ("D", "D-routed"):
                ce = -(q * logits[:, :-1].log_softmax(-1)).sum(-1)
                mask = inputs["completion_mask"]
                expected = 0.25 + ((ce * mask).sum(-1) / mask.sum(-1)).mean() / 4
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(torch.autograd.grad(actual, logits)[0], torch.autograd.grad(expected, logits)[0])


if __name__ == "__main__":
    unittest.main()
