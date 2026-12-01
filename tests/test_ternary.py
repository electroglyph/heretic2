import unittest
from types import SimpleNamespace

import torch

from heretic.modifiers.ternary import ablate_writer, writer_names


class TestPackedAblation(unittest.TestCase):
    def test_quantized_output_projection(self):
        rng = torch.Generator().manual_seed(42)
        q = torch.randint(-1, 2, (256, 2, 128), generator=rng).float()
        scales = torch.full((256, 2), 0.125)
        matrix = SimpleNamespace(rows=256, width=256, shadows=q.clone(), scales=scales)
        d = torch.randn(256, generator=rng)
        stats = ablate_writer(matrix, d, 1., rng)
        edited = matrix.shadows
        actual = (d / d.norm()) @ (edited * scales.unsqueeze(-1)).flatten(1)
        self.assertAlmostEqual(actual.norm().item(), stats["after_norm"], places=5)
        self.assertLess(stats["after_norm"], stats["before_norm"])
        self.assertEqual(stats["trit_flips"], (edited != q).sum().item())
        self.assertTrue(torch.all((edited == 0) | (edited.abs() == 1)))
        self.assertIn("blk.3.attn_output.weight", writer_names(3, 4))
        self.assertIn("blk.0.ssm_out.weight", writer_names(0, 4))

    def test_prefill_closes_existing_reasoning_opener(self):
        from heretic.modifiers.liber_targets import format_prefill_texts

        class Tokenizer:
            pad_token_id = 0

            def apply_chat_template(self, *args, **kwargs):
                return "assistant\n<think>\n"

            def __call__(self, texts, **kwargs):
                return texts

        self.assertEqual(format_prefill_texts(Tokenizer(), ["prompt"], ""),
                         ["assistant\n<think>\n</think>\n"])
