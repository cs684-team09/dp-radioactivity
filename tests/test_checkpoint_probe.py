import importlib.util
import math
import unittest

from checkpoint_probe import answer_totals, green_positions


class CheckpointProbeTests(unittest.TestCase):
    def test_green_positions_exclude_prompt_and_repeated_contexts(self):
        self.assertEqual(green_positions([7, 4, 7, 4, 8, 9], 1), [1, 4])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_teacher_targets_and_green_probabilities_use_aligned_logits(self):
        import torch

        class Green:
            def __init__(self, token):
                self.mask = lambda _: torch.arange(4) == token

        # Prompt is 0; the saved answer is 1, 2. Only context 1
        # has a following answer token, and its green mass is 70%.
        logits = torch.tensor([[.1, .6, .2, .1],
                               [.1, .1, .7, .1],
                               [.7, .1, .1, .1]]).log()
        nll, tokens, masses, positions = answer_totals(logits, [0, 1, 2], 1, [Green(2), Green(3)])
        self.assertEqual((tokens, positions), (2, 1))
        self.assertAlmostEqual(nll, -math.log(.6) - math.log(.7), places=6)
        self.assertAlmostEqual(masses[0], .7, places=6)
        self.assertAlmostEqual(masses[1], .1, places=6)
