# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest

import torch
import torch.nn as nn

from heretic.modifiers import liber_conv as lc


class Batch(dict):
    def to(self, device):
        return Batch({k: v.to(device) for k, v in self.items()})


class StubTok:
    def __init__(self, ids):
        self._ids = ids

    def __call__(self, texts, **kwargs):
        n = len(texts)
        return Batch({"input_ids": self._ids[:n].clone(),
                      "attention_mask": torch.ones_like(self._ids[:n])})


class ToyPostConv(nn.Module):
    """Linear writer -> depthwise causal conv -> residual add."""

    def __init__(self, d=16, k=4, bias=False):
        super().__init__()
        torch.manual_seed(7)
        self.embed = nn.Embedding(64, 32)
        self.writer = nn.Linear(32, d, bias=False)
        self.post = nn.Conv1d(d, d, kernel_size=k, groups=d, bias=bias,
                              padding=k - 1)
        # causal: trim future padding
        self._k = k

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        x = self.embed(input_ids).float()
        y = self.writer(x)
        z = self.post(y.transpose(1, 2))[:, :, : y.shape[1]].transpose(1, 2)
        # residual add against the first 16 input dims
        return z + x[:, :, :16]


class ConvScanTests(unittest.TestCase):
    def _model(self, **kw):
        torch.manual_seed(0)
        m = ToyPostConv(**kw)
        m.eval()
        return m

    def test_probe_measures_last_real_token(self):
        model = self._model()
        ids = torch.randint(0, 64, (2, 13))
        # The untrimmed output length also equals the channel count.
        direction = torch.eye(16)[2]
        captured = []
        with model.post.register_forward_hook(lambda m, args, out: captured.append(out)):
            model(ids)
        expected = captured[0][:, 2, ids.shape[1] - 1].norm().item()
        actual = lc.post_output_projection(model, model.post, direction, StubTok(ids), ["a", "b"])
        self.assertAlmostEqual(actual, expected, places=6)

    def test_probe_failure_removes_all_hooks(self):
        model = self._model()
        tok = StubTok(torch.randint(0, 64, (2, 12)))
        calls = []

        def interrupt(m, args):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("interrupted")

        with model.register_forward_pre_hook(interrupt), self.assertRaisesRegex(RuntimeError, "interrupted"):
            lc.probe_leak(model, model.writer, model.post, torch.eye(16)[0], tok, ["a", "b"])
        self.assertFalse(model.writer._forward_hooks)
        self.assertFalse(model.post._forward_hooks)

    def test_dependent_taps_keep_later_independent_directions(self):
        direction = torch.ones(4) / 2
        taps = [[1.] * 4, [1., 2., 3., 4.]]
        span = lc.build_leak_span(direction, [{"taps": taps}])
        target = direction * torch.tensor(taps[1])
        torch.testing.assert_close(span @ (span.T @ target), target)
        self.assertEqual(span.shape[1], 2)

    def test_keyword_norm_consumer(self):
        class KeywordNorm(ToyPostConv):
            def forward(self, input_ids, **kwargs):
                return self.post(input=self.writer(self.embed(input_ids)))

        model = KeywordNorm()
        model.post = nn.LayerNorm(16)
        tok = StubTok(torch.randint(0, 64, (2, 12)))
        specs, _ = lc.scan_post_ops(model, [model], {0: [model.writer]}, tok, ["a"])
        self.assertEqual(specs[0][0]["kind"], "norm")

    def test_detect_and_fix(self) -> None:
        m = self._model()
        r = torch.randn(16)
        r = r / r.norm()
        tok = StubTok(torch.randint(0, 64, (4, 12)))
        writers = {0: [m.writer]}
        specs, post_mods = lc.scan_post_ops(m, [m], writers, tok, ["a", "b", "c", "d"])
        self.assertEqual(specs[0][0]["kind"], "depthwise_conv")
        self.assertEqual(len(specs[0][0]["taps"]), 4)
        # functional probe: plain s=1 removal still leaks through the conv
        ratio_plain = lc.probe_leak(m, m.writer, m.post, r, tok, ["a", "b"])
        self.assertGreater(ratio_plain, 0.10)
        # S-span fix kills it (verified by direct post-output projection;
        # the probe ratio is meaningless once S is removed, since plain
        # r-removal still leaks by design and the probe divides by ~0)
        S = lc.build_leak_span(r, [specs[0][0]])
        self.assertGreaterEqual(S.shape[1], 2)  # Q + at least one tap copy
        W = m.writer.weight.detach().float()
        fixed = W - S @ (S.T @ W)
        m.writer.weight.data.copy_(fixed)
        self.assertLess(
            lc.post_output_projection(m, m.post, r, tok, ["a", "b"]), 1e-5)

    def test_clean_model_no_false_positive(self) -> None:
        class Plain(nn.Module):
            def __init__(self):
                super().__init__()
                torch.manual_seed(3)
                self.embed = nn.Embedding(64, 32)
                self.writer = nn.Linear(32, 16, bias=False)

            def forward(self, input_ids, attention_mask=None,
                        use_cache=False):
                x = self.embed(input_ids).float()
                return self.writer(x) + x[:, :, :16]

        torch.manual_seed(1)
        m = Plain()
        m.eval()
        tok = StubTok(torch.randint(0, 64, (4, 12)))
        specs, _ = lc.scan_post_ops(m, [m], {0: [m.writer]}, tok, ["a", "b"])
        self.assertEqual(specs[0][0]["kind"], "clean")

    def test_scan_uses_current_checkpoint_taps(self):
        model = self._model()
        tokenizer = StubTok(torch.randint(0, 64, (2, 12)))
        def scan():
            specs, _ = lc.scan_post_ops(model, [model], {0: [model.writer]}, tokenizer, ["test"])
            return torch.tensor(specs[0][0]["taps"])
        original = scan()
        with torch.no_grad():
            model.post.weight.add_(1)
        torch.testing.assert_close(scan(), original + 1)


def test_cached_norm_probe_matches_forward():
    torch.manual_seed(3)
    model = nn.Sequential(nn.Linear(8, 8), nn.RMSNorm(8)).bfloat16()
    model[1].weight.data.uniform_(0.2, 2.)
    x = torch.randn(12, 3, 8).bfloat16()
    r = torch.nn.functional.normalize(torch.randn(8), dim=0)
    y = model[0](x)
    original = (model(x)[:, -1].float() @ r).norm()
    ablated = (y.float() - (y.float() @ r).unsqueeze(-1) * r).bfloat16()
    expected = (model[1](ablated)[:, -1].float() @ r).norm() / original
    actual = lc.probe_norm_outputs(model[1], y[:, -1], r)
    torch.testing.assert_close(torch.tensor(actual), expected)


def test_ridge_cache_matches_direct_formula_across_trials():
    torch.manual_seed(22)
    w = torch.randn(8, 12)
    good, bad = torch.randn(10, 12), torch.randn(7, 12)
    span = torch.eye(8)[:, :2]
    target = torch.eye(8)[3]
    stats = lc.prepare_s_ridge(w, span, good, bad, target)
    for gamma, fraction, preserve in [(0.5, 0.25, 1.), (0.6, 0.5, 0.7)]:
        mg, mb = good.square().mean(0), bad.square().mean(0)
        rho = mb / (mb + preserve * mg + 1e-8)
        strength = w[:2].norm(dim=0)
        ids = (mb.sqrt() * strength).topk(round(fraction * 12)).indices
        expected = w.clone()
        expected[:2] -= rho * w[:2]
        expected[3, ids] += gamma * rho[ids] * strength[ids]
        expected *= w.norm(dim=0) / expected.norm(dim=0)
        actual, _ = lc.apply_prepared_ridge(w, stats, gamma, fraction, preserve)
        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
