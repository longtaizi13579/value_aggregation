"""CPU checks of native readouts and benchmark scoring; no checkpoint download."""

from types import SimpleNamespace
import unittest

import numpy as np
import torch
from transformers import AutoModel, LlamaConfig, Qwen3Config

from va_eval.encoder import ValueEncoder, gqa_wva, tokenize
from va_eval.evaluate import score_task
from va_eval.prepare import with_instruction


class AsciiTokenizer:
    pad_token_id, eos_token_id, bos_token_id = 0, 2, 1

    def encode(self, text, add_special_tokens=True):
        return ([1] if add_special_tokens else []) + [ord(c) for c in text]

    def __call__(self, texts, **kwargs):
        return {"input_ids": [self.encode(t, kwargs["add_special_tokens"]) for t in texts]}

    def decode(self, ids, **_):
        return "".join(chr(i) for i in ids if i > 2)


class ReadoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_truncation_preserves_final_quote(self):
        tok = AsciiTokenizer()
        rows, trimmed = tokenize(tok, ["a", "long text " * 100], "futureeol-means", 100)
        self.assertEqual(trimmed, 1)
        self.assertEqual(len(rows[1]), 100)
        self.assertEqual(rows[1][0], 1)
        self.assertTrue(tok.decode(rows[1]).endswith('" means in one word: "'))

    def test_gqa_weights_match_expanded_attention(self):
        torch.manual_seed(41)
        q = torch.randn(2, 4, 7, 8)
        k, v = torch.randn(2, 2, 2, 7, 8)
        keep = torch.tensor([[0, 0, 1, 1, 1, 1, 1], [1] * 7], dtype=torch.bool)
        scale = 8 ** -.5
        expanded = k.repeat_interleave(2, dim=1)
        logits = torch.einsum("bhd,bhtd->bht", q[:, :, -1], expanded) * scale
        weights = logits.masked_fill(~keep[:, None], -torch.inf).softmax(-1).mean(1)
        expected = torch.einsum("bt,bhtd->bhd", weights, v).flatten(1)
        torch.testing.assert_close(gqa_wva(q, k, v, keep, scale), expected)

    def test_native_readouts_leave_hidden_state_unchanged(self):
        for config, num_kv in ((LlamaConfig, 4), (Qwen3Config, 2)):
            with self.subTest(config=config.__name__):
                torch.manual_seed(18)
                model = AutoModel.from_config(config(
                    vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                    num_attention_heads=4, num_key_value_heads=num_kv, head_dim=8,
                ), attn_implementation="sdpa").eval()
                enc = ValueEncoder(model, AsciiTokenizer(), layers=(0, 1))
                rows = [[1, 49, 50], [1, 51, 52, 53]]
                with torch.inference_mode():
                    expected = model(torch.tensor([rows[0]]), use_cache=False).last_hidden_state[:, -1]
                extraction = ("va", "wva", "alignedwva", "pre-wo", "last-hidden")
                single, batched = enc.forward(rows[:1], extraction), enc.forward(rows, extraction)
                torch.testing.assert_close(single["last-hidden"], expected)
                for key in extraction:
                    torch.testing.assert_close(batched[key][:1], single[key], atol=1e-6, rtol=1e-4)
                    self.assertEqual(tuple(batched[key].shape), (2, enc.widths[key]))
                self.assertEqual(enc.widths["wva"], num_kv * 8)
                if num_kv == 4:
                    torch.testing.assert_close(single["wva"], single["pre-wo"], rtol=0, atol=0)
                else:
                    self.assertNotEqual(enc.widths["wva"], enc.widths["pre-wo"])
                result = enc.encode(["sample", "sample", "other"], methods=extraction)
                for v in result.values():
                    np.testing.assert_allclose(np.linalg.norm(v, axis=-1), 1, atol=1e-6)
                    np.testing.assert_array_equal(v[0], v[1])


class BenchmarkTest(unittest.TestCase):
    def test_raw_dot_can_reverse_ranking(self):
        task = "SciFact"
        data = {"task": task, "kind": "ir", "pools": None, "ignore_self": False,
                "queries": {"q": with_instruction(task, "query")},
                "docs": {"positive": "in direction", "negative": "long vector"},
                "qrels": {"q": {"positive": 1}}}
        vectors = {"query": [1, 0], "in direction": [1, 0], "long vector": [2, 2]}

        def encode(texts, methods, **_):
            x = np.array([vectors[t] for t in texts], dtype=np.float32)
            return {"va": x / np.linalg.norm(x, axis=-1, keepdims=True) if normalized else x}

        enc = SimpleNamespace(encode=encode)
        for normalized, want in ((True, 1), (False, 1 / np.log2(3))):
            metric = score_task(enc, data, ("va",), "plain")["scores"]["va"]["ndcg_cut_10"]
            self.assertAlmostEqual(metric, want)


if __name__ == "__main__":
    unittest.main()
