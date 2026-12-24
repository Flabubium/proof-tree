"""Offline checks against the unpadded teacher-forcing reference."""

import unittest
from dataclasses import fields, replace
from unittest.mock import patch

import torch
from transformers import Olmo3Config, Olmo3ForCausalLM, Qwen3Config, Qwen3ForCausalLM

from math_circuits.batching import InferenceConfig, batches, encode
from math_circuits.models import CaptureConfig, DenseAdapter, load_model


def tokenise(text, *, add_special_tokens, return_offsets_mapping):
    assert not add_special_tokens and return_offsets_mapping
    return {
        "input_ids": list(text.encode()),
        "offset_mapping": [
            (i, i + 1) for i, char in enumerate(text) for _ in char.encode()
        ],
    }


class Batching(unittest.TestCase):
    def test_encoding(self):
        example = encode(tokenise, 7, "π", "xé", 5)
        self.assertEqual(example.index, 7)
        self.assertEqual(example.token_ids.tolist(), list("πxé".encode()))
        self.assertEqual(
            example.offsets.tolist(), [[0, 1]] * 2 + [[1, 2], [2, 3], [2, 3]]
        )
        self.assertEqual(example.boundary, 1)
        self.assertEqual(example.target_bytes, 3)
        self.assertEqual(example.length, 4)
        for prompt, target in [("", "a"), ("a", ""), ("π", "xé")]:
            with self.assertRaises(ValueError):
                encode(tokenise, 0, prompt, target, 4)

    def test_padded_budget(self):
        examples = [
            encode(tokenise, i, "a" * length, "b", 8)
            for i, length in enumerate([2, 5, 1, 2, 3])
        ]
        config = InferenceConfig(max_batch_size=2, max_batch_tokens=6)

        def groups(settings):
            return [[e.index for e in batch] for batch in batches(examples, settings)]

        self.assertEqual(groups(config), [[2, 0], [3, 4], [1]])
        self.assertEqual(
            groups(replace(config, length_bucketing=False)), [[0], [1], [2, 3], [4]]
        )
        self.assertEqual(list(batches([], config)), [])
        for key in ("max_batch_tokens", "max_sequence_tokens"):
            with self.assertRaises(ValueError):
                groups(replace(config, **{key: 4}))
        for key in ("max_batch_size", "max_batch_tokens", "max_sequence_tokens"):
            with self.assertRaises(ValueError):
                replace(config, **{key: 0})

    @patch("math_circuits.models.AutoTokenizer.from_pretrained")
    @patch("math_circuits.models.AutoModelForCausalLM.from_pretrained")
    def test_backend(self, model, tokeniser):
        model.return_value = Qwen3ForCausalLM(tiny_config(Qwen3Config))
        load_model("local")
        self.assertNotIn("attn_implementation", model.call_args.kwargs)
        load_model("local", attention_backend="eager")
        self.assertEqual(model.call_args.kwargs["attn_implementation"], "eager")
        self.assertNotIn("attn_implementation", tokeniser.call_args.kwargs)


def tiny_config(cls):
    return cls(
        vocab_size=256,
        eos_token_id=1,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_hidden_layers=2,
        head_dim=8,
        max_position_embeddings=128,
    )


class BatchedInference(unittest.TestCase):
    pairs = [("longer", "x"), ("π", "a\x00é"), ("b", "c"), ("abc", "defgh")]

    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            cls.adapters = [
                DenseAdapter(Qwen3ForCausalLM(tiny_config(Qwen3Config)), tokenise),
                DenseAdapter(Olmo3ForCausalLM(tiny_config(Olmo3Config)), tokenise),
            ]
        cls.examples = [
            encode(tokenise, 10 - i, prompt, target, 32)
            for i, (prompt, target) in enumerate(cls.pairs)
        ]

    def check_reference(self, adapter, config, layer):
        with patch.object(
            adapter.model, "forward", wraps=adapter.model.forward
        ) as call:
            results = adapter.observe_batch(
                self.examples, config=config, zero_mlp=layer
            )
        call.assert_called_once()
        self.assertFalse(call.call_args.kwargs["use_cache"])
        mask = call.call_args.kwargs["attention_mask"]
        for row, (obs, pair, example) in enumerate(
            zip(results, self.pairs, self.examples, strict=True)
        ):
            self.assertEqual(mask[row].tolist(), [i < example.length for i in range(7)])
            expected = adapter.observe(*pair, config=config, zero_mlp=layer)
            for field in fields(obs):
                actual = getattr(obs, field.name)
                reference = getattr(expected, field.name)
                if isinstance(actual, torch.Tensor):
                    self.assertEqual(actual.device.type, "cpu")
                    self.assertTrue(actual.is_contiguous())
                    torch.testing.assert_close(actual, reference)
                elif field.name == "nll":
                    self.assertAlmostEqual(actual, reference, places=4)
                else:
                    self.assertEqual(actual, reference)
            if config.token_nll:
                self.assertEqual(obs.token_nll.dtype, torch.float32)
                self.assertEqual(obs.token_nll.sum().item(), obs.nll)
            if layer is not None:
                boundary = 0 if config.positions == "boundary" else obs.boundary
                self.assertEqual(obs.mlp_outputs[layer, boundary].count_nonzero(), 0)

    def test_modes(self):
        for adapter in self.adapters:
            for mode in ("all", "prompt", "boundary"):
                for layer in (None, 0):
                    with self.subTest(
                        model=adapter.model.config.model_type, mode=mode, layer=layer
                    ):
                        self.check_reference(
                            adapter, CaptureConfig(mode, True, True), layer
                        )
            self.check_reference(adapter, CaptureConfig(), None)

    def test_common_logit_prefix(self):
        config = CaptureConfig(token_nll=True)
        for adapter in self.adapters:
            results = adapter.observe_batch(self.examples[:2], config=config)
            for obs, pair in zip(results, self.pairs[:2], strict=True):
                expected = adapter.observe(*pair, config=config)
                torch.testing.assert_close(obs.token_nll, expected.token_nll)

    def test_native_precision(self):
        adapter = DenseAdapter(
            Qwen3ForCausalLM(tiny_config(Qwen3Config)).bfloat16(), tokenise
        )
        result = adapter.observe_batch(
            self.examples[:1], config=CaptureConfig("boundary", True, True)
        )[0]
        self.assertEqual(result.residuals.dtype, torch.bfloat16)
        assert result.mlp_activations is not None
        self.assertEqual(result.mlp_activations.dtype, torch.bfloat16)
        expected = adapter.observe(*self.pairs[0], config=CaptureConfig(token_nll=True))
        torch.testing.assert_close(result.token_nll, expected.token_nll)

    def test_cleanup(self):
        for adapter in self.adapters:
            self.assertEqual(adapter.observe_batch([]), [])
            for layer in (-1, len(adapter.blocks)):
                with self.assertRaises(ValueError):
                    adapter.observe_batch(self.examples, zero_mlp=layer)
            with patch.object(
                adapter.blocks[1], "forward", side_effect=RuntimeError("broken")
            ):
                with self.assertRaisesRegex(RuntimeError, "broken"):
                    adapter.observe_batch(
                        self.examples,
                        config=CaptureConfig(mlp_activations=True),
                        zero_mlp=0,
                    )
            for module in adapter.blocks.modules():
                self.assertFalse(module._forward_hooks)
                self.assertFalse(module._forward_pre_hooks)
