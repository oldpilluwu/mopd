"""Regression checks for the two matched distillation objectives."""

from collections import defaultdict
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from trl import GRPOTrainer

from trainer import DistillTrainer


class MatchedExperimentTest(unittest.TestCase):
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
        trainer = SimpleNamespace(arm="smopd-routed", teachers=[0, 1])
        calls = []

        def score(teacher, selected, mask, length):
            calls.append((teacher, selected.flatten().tolist()))
            logits = torch.arange(32).float() * (1 if teacher == 0 else -1)
            return logits.expand(len(selected), length, -1)

        for routes in (torch.tensor([1, 0, 1]), torch.tensor([0, 0, 0])):
            calls.clear()
            with patch("trainer.completion_logits", side_effect=score):
                tokens, mass = DistillTrainer._teacher_target(trainer, ids, ids, answers, routes)
            expected = [(i, torch.where(routes == i)[0].tolist()) for i in (0, 1) if (routes == i).any()]
            self.assertEqual(calls, expected)
            for row, teacher in enumerate(routes.tolist()):
                top = torch.arange(31, 15, -1) if teacher == 0 else torch.arange(16)
                torch.testing.assert_close(tokens[row], top.expand(2, -1))
                torch.testing.assert_close(mass[row], (-torch.arange(16).float()).softmax(0).expand(2, -1))

    def test_masked_sum_and_gradient_match_dense_kl(self):
        class Student(torch.nn.Module):
            def forward(self):
                return SimpleNamespace(logits=logits)

        inputs = dict(prompt_ids=torch.ones(2, 1), prompt_mask=torch.ones(2, 1),
                      completion_ids=torch.zeros(2, 3), completion_mask=torch.tensor([[1, 0, 0], [1, 1, 1]]))
        for arm in ("smopd", "smopd-routed"):
            logits = torch.linspace(-1, 1, 40).reshape(2, 4, 5).requires_grad_()
            ids = torch.tensor([0, 0 if arm == "smopd" else 2, 4]).expand(2, 3, -1)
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
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(torch.autograd.grad(actual, logits)[0], torch.autograd.grad(expected, logits)[0])


if __name__ == "__main__":
    unittest.main()
