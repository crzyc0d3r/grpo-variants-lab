"""Behavioral checks for the six examples, optimization and report generation."""

import json
import math
import unittest

import torch

import lab
from policy import DTYPE, METHODS, advantages, objective, refill, train


class Examples(unittest.TestCase):
    def test_all_correct_and_mixed(self):
        self.assertEqual(lab.baseline(True)["right"], [0] * 4)
        mixed = lab.baseline(False)
        self.assertEqual(mixed["labels"], ["Paris", "Lyon", "Paris", "Rome"])
        self.assertEqual(mixed["group_mean"], 0.5)
        self.assertEqual(mixed["right"], [1, -1, 1, -1])

    def test_dr_grpo_removes_length_and_scale(self):
        case = lab.length_case(8)
        self.assertEqual(case["left"], [1, -0.5, 1, -0.25])
        self.assertEqual(case["right"], [0.0625, -0.0625, 0.0625, -0.0625])
        self.assertEqual(lab.length_case(16)["right"][1], -0.03125)
        with self.assertRaisesRegex(ValueError, "budget"):
            lab.length_case(3)

    def test_dapo_draw_and_refill(self):
        self.assertEqual(lab.sampling(1)["kept"], ["Spain"])
        self.assertEqual(lab.sampling(2)["kept"], ["Spain", "Peru"])
        with self.assertRaisesRegex(ValueError, "Only 1"):
            refill(torch.tensor([[1, 0], [1, 1]]), 2)
        with self.assertRaisesRegex(ValueError, "binary"):
            refill(torch.tensor([[1, 2]]), 1)

    def test_gspo_geometric_mean(self):
        case = lab.sequence(2)
        self.assertEqual(case["geometric_mean"], 1)
        self.assertAlmostEqual(case["left"][0], 1 / 6)
        self.assertEqual(case["left"][-1], 0)
        for value in case["right"]:
            self.assertAlmostEqual(value, 1 / 3)

    def test_gspo_can_clip_whole_reply(self):
        self.assertEqual(lab.slopes("GSPO", [[0.4, 0.8]], [[0.4, 0.4]], [1], [2]),
                         [[0, 0]])

    def test_cispo_retains_capped_gradient(self):
        case = lab.clipped(50)
        self.assertEqual(case["ratio"], 1.25)
        self.assertEqual(case["left"], [0])
        self.assertEqual(case["right"], [1.2])
        self.assertEqual(lab.clipped(20)["right"], [0.8])
        self.assertAlmostEqual(lab.clipped(44)["right"][0], 1.1)

    def test_negative_advantage_clips_low_not_high(self):
        args = ([[0.2, 0.6]], [[0.4, 0.4]], [-1], [2])
        low, high = lab.slopes("GRPO", *args)[0]
        self.assertEqual(low, 0)
        self.assertAlmostEqual(high, -0.75)
        self.assertEqual(lab.slopes("CISPO", *args)[0], [-0.4, -0.6])

    def test_format_and_correctness(self):
        self.assertEqual(lab.city_rewards('["Paris"]'), [1, 1])
        self.assertEqual(lab.city_rewards("Paris"), [1, 0])
        self.assertEqual(lab.city_rewards('["Lyon"]'), [0, 1])
        self.assertEqual(lab.city_rewards("Nice"), [0, 0])
        self.assertEqual(lab.city_rewards('[3]'), [0, 0])

    def test_gdpo_point_rarity_reversal(self):
        rare = lab.multiple(False)
        self.assertEqual(rare["left"][0], rare["left"][1])
        self.assertGreater(rare["right"][0], rare["right"][1])
        swapped = lab.multiple(True)
        self.assertLess(swapped["right"][0], swapped["right"][1])

    def test_gdpo_normalizes_entire_batch(self):
        rewards = torch.tensor([[[1, 0], [0, 0]], [[1, 1], [0, 0]]])
        got = advantages("GDPO", rewards)
        self.assertAlmostEqual(got.std(correction=0).item(), 1)
        self.assertAlmostEqual(got[1, 0].item(), 2 * got[0, 0].item())

    def test_export_includes_all_cases(self):
        data = lab.experiments()
        self.assertEqual(tuple(data), METHODS)
        self.assertEqual(len(data["CISPO"]), 61)
        html = lab.render({"cases": data})
        payload = html.partition("const report = ")[2].split(";\n", 1)[0]
        self.assertEqual(json.loads(payload)["cases"], data)


class Policy(unittest.TestCase):
    def test_token_mean_and_asymmetric_clipping(self):
        args = ([[0.5, 0.4], [0.4, 0.4]], [[0.4, 0.4]] * 2, [1, -1], [1, 2])
        first, second = lab.slopes("DAPO", *args)
        self.assertAlmostEqual(first[0], 1.25 / 3)
        self.assertEqual(first[1], 0)
        self.assertAlmostEqual(second[0], -1 / 3)
        self.assertEqual(lab.slopes("GRPO", *args)[0][0], 0)

    def test_frozen_reference_padding_and_rewards(self):
        for method in METHODS:
            with self.subTest(method=method):
                old = torch.tensor([[[-1.0, -math.inf]]], requires_grad=True)
                current = old.detach().clone().requires_grad_()
                valid = torch.tensor([[[True, False]]])
                signal = torch.ones((1, 1), requires_grad=True)
                objective(method, current, old, valid, signal).backward()
                self.assertIsNone(old.grad)
                self.assertIsNone(signal.grad)
                self.assertEqual(current.grad[0, 0, 1].item(), 0)
                self.assertGreater(current.grad[0, 0, 0].item(), 0)

    def test_invalid_cases_fail(self):
        logp = torch.zeros((1, 1, 2), dtype=DTYPE)
        valid = torch.ones_like(logp, dtype=torch.bool)
        for method, probs, mask in [
            ("other", logp, valid), ("GRPO", logp + 1, valid),
            ("GRPO", logp, ~valid), ("GSPO", logp, valid.float())
        ]:
            with self.assertRaises(ValueError):
                objective(method, probs, logp, mask, torch.ones((1, 1)))

    def test_equal_rewards_are_finite(self):
        for method in METHODS:
            x = advantages(method, torch.ones((2, 4, 2)))
            self.assertTrue((x == 0).all())

    def test_tiny_training_improves_probability(self):
        for method in METHODS:
            trace = train(method)
            self.assertEqual(len(trace.paris), 13)
            self.assertGreater(trace.paris[-1], trace.paris[0])
            self.assertEqual(trace.groups_used, 96)
            self.assertEqual(trace.groups_drawn > 96, method == "DAPO")


if __name__ == "__main__":
    unittest.main()
