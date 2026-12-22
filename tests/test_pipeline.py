"""Offline integration tests: real decoder implementations with random tiny weights."""

import io
import json
import os
import tempfile
from contextlib import chdir, redirect_stdout
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from datasets import Dataset
from safetensors.torch import load_file
from transformers import Olmo3Config, Olmo3ForCausalLM, Qwen3Config, Qwen3ForCausalLM

from math_circuits.analysis import compare, domain_probe, effects, layer_cka
from math_circuits.storage import capture
from math_circuits.cli import main
from math_circuits.data import MathlibDataset, cohort
from math_circuits.models import CaptureConfig, DenseAdapter


class ByteTokens:
    def __call__(self, text, **kwargs):
        return {
            "input_ids": list(text.encode()),
            "offset_mapping": [
                (i, i + 1) for i, char in enumerate(text) for _ in char.encode()
            ],
        }


def examples():
    rows = [
        dict(
            filename=f"Mathlib/{domain}/{i}.lean",
            type="lemma",
            statement=f"name{i} : {domain} {i}",
            proof="by simp",
            commit="abc",
            symbolic_name=f"{domain}.name{i}",
            docstring=f"Documentation for {domain}.name{i}",
        )
        for domain in ["A", "B"]
        for i in range(20)
    ]
    return MathlibDataset().prepare(Dataset.from_list(rows))


def adapters():
    for config, model, width in [
        (Qwen3Config, Qwen3ForCausalLM, 16),
        (Olmo3Config, Olmo3ForCausalLM, 24),
    ]:
        cfg = config(
            vocab_size=256,
            eos_token_id=1,
            hidden_size=width,
            intermediate_size=32,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_hidden_layers=2,
            head_dim=width // 2,
            max_position_embeddings=128,
        )
        yield DenseAdapter(model(cfg), ByteTokens())


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        cls.models = list(adapters())
        cls.data = examples()
        cls.rows = cohort(cls.data, ["A", "B"], 10, 42)

    def test_metadata_survives_sampling(self):
        self.assertEqual(len(self.data), 40)
        self.assertEqual(len(self.rows), 20)
        for row in self.rows:
            self.assertEqual(
                row["docstring"], f"Documentation for {row['symbolic_name']}"
            )

    def test_split(self):
        self.assertEqual(self.rows, cohort(self.data, ["A", "B"], 10, 42))
        self.assertEqual(len({r["id"] for r in self.rows}), 20)
        self.assertTrue(all("name" not in r["prompt"] for r in self.rows))
        for split in ["dev", "train", "test"]:
            files = {r["filename"] for r in self.rows if r["split"] == split}
            self.assertTrue(files)
            self.assertFalse(
                any(r["filename"] in files for r in self.rows if r["split"] != split)
            )

    def test_loss_and_hooks(self):
        for adapter in self.models:
            clean = adapter.observe("abc", "def")
            alternate = adapter.observe("abc", "ghi")
            torch.testing.assert_close(
                clean.residuals[:, :3], alternate.residuals[:, :3]
            )
            self.assertIsNone(clean.mlp_activations)
            self.assertIsNone(clean.token_nll)
            ids = torch.tensor([list(b"abcdef")])
            labels = ids.clone()
            labels[:, :3] = -100
            expected = adapter.model(ids, labels=labels).loss.item() * 3
            self.assertAlmostEqual(clean.nll, expected, places=4)
            changed = adapter.observe("abc", "def", zero_mlp=0)
            self.assertFalse(torch.equal(clean.residuals, changed.residuals))
            self.assertEqual(
                changed.mlp_outputs[0, changed.boundary].count_nonzero(), 0
            )
            with patch.object(
                adapter.model, "forward", side_effect=RuntimeError("broken")
            ):
                with self.assertRaises(RuntimeError):
                    adapter.observe("abc", "def", zero_mlp=0)
            self.assertFalse(adapter.blocks[0].mlp._forward_hooks)
            self.assertFalse(adapter.blocks[0]._forward_hooks)
            self.assertEqual(clean.nll, adapter.observe("abc", "def").nll)

    def test_components_and_positions(self):
        for adapter in self.models:
            obs = adapter.observe(
                "abc", "def", config=CaptureConfig(mlp_activations=True, token_nll=True)
            )
            self.assertEqual(obs.positions.tolist(), list(range(5)))
            self.assertEqual(obs.token_ids.tolist(), list(b"abcdef"))
            self.assertEqual(obs.offsets.tolist(), [[i, i + 1] for i in range(6)])
            self.assertEqual(obs.mlp_activations.shape, (2, 5, 32))
            self.assertEqual(obs.token_nll.shape, (3,))
            self.assertEqual(obs.token_nll.sum().item(), obs.nll)
            with torch.inference_mode():
                state = adapter.model.get_input_embeddings()(obs.token_ids[:-1])
                for i, block in enumerate(adapter.blocks):
                    state = state + obs.attention_outputs[i] + obs.mlp_outputs[i]
                    torch.testing.assert_close(state, obs.residuals[i])
                    projected = block.mlp.down_proj(obs.mlp_activations[i])
                    if hasattr(block, "post_feedforward_layernorm"):
                        projected = block.post_feedforward_layernorm(projected)
                    torch.testing.assert_close(projected, obs.mlp_outputs[i])
            for mode, start in [("prompt", 0), ("boundary", 2)]:
                small = adapter.observe(
                    "abc", "def", config=CaptureConfig(positions=mode)
                )
                self.assertEqual(small.positions.tolist(), list(range(start, 3)))
                torch.testing.assert_close(small.residuals, obs.residuals[:, start:3])
                self.assertEqual(small.nll, obs.nll)

    def test_variable_length_shards(self):
        adapter = next(adapters())
        adapter.model.bfloat16()
        rows = [
            dict(self.rows[i], split="dev", proof=p)
            for i, p in enumerate(["a", "longer proof"])
        ]
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "dev.npz"
            capture(
                adapter,
                {"rows": rows},
                "dev",
                {},
                output=output,
                config=CaptureConfig(token_nll=True, mlp_activations=True),
            )
            with np.load(output) as index:
                lengths = []
                for i, path in enumerate(index["shards"]):
                    data = load_file(output.parent / path)
                    self.assertEqual(data["residuals"].dtype, torch.bfloat16)
                    lengths.append(len(data["positions"]))
                    self.assertEqual(lengths[-1], len(data["token_ids"]) - 1)
                    self.assertEqual(data["token_nll"].sum().item(), index["nll"][i])
                    np.testing.assert_array_equal(
                        data["residuals"][:, data["boundary"]].float().numpy(),
                        index["states"][i],
                    )
                self.assertNotEqual(*lengths)

    def test_local_tracking(self):
        from mlflow import MlflowClient

        config = Path("configs/algebra.toml").resolve()
        adapter = self.models[0]

        def run(*args):
            with (
                patch("sys.argv", ["proof-tree", "--config", str(config), *args]),
                redirect_stdout(io.StringIO()) as out,
            ):
                main()
            return out.getvalue()

        with (
            tempfile.TemporaryDirectory() as folder,
            chdir(folder),
            patch.dict(
                os.environ, MLFLOW_TRACKING_URI="", MLFLOW_EXPERIMENT_NAME="test"
            ),
            patch.object(MathlibDataset, "load", return_value=self.data),
            patch("math_circuits.data.cohort", return_value=self.rows),
            patch(
                "math_circuits.models.load_model",
                return_value=(adapter.model, adapter.tokeniser),
            ),
        ):
            run("prepare", "manifest.json")
            run("capture", "manifest.json", "dev.npz", "--model", "debug")
            self.assertIn("cka", json.loads(run("compare", "dev.npz", "dev.npz")))
            with self.assertRaises(SystemExit), patch("sys.stderr", io.StringIO()):
                run("prepare", "manifest.json")
            client = MlflowClient(tracking_uri="sqlite:///runs/mlflow.db")
            experiment = client.get_experiment_by_name("test")
            assert experiment is not None
            runs = client.search_runs([experiment.experiment_id])
            self.assertEqual(
                sorted(r.info.status for r in runs), ["FAILED"] + ["FINISHED"] * 2
            )
            self.assertEqual({r.info.run_name for r in runs}, {"prepare", "capture"})
            capture_run = next(r for r in runs if r.info.run_name == "capture")
            self.assertEqual(
                set(capture_run.data.metrics),
                {
                    "examples",
                    "mean_nll",
                    "mean_bits_per_byte",
                    "bits_per_byte/A",
                    "bits_per_byte/B",
                },
            )
            self.assertEqual(capture_run.data.params["split"], "dev")
            self.assertNotIn("zero_mlp", capture_run.data.params)
            self.assertEqual(
                [f.path for f in client.list_artifacts(capture_run.info.run_id)],
                ["config.json"],
            )

    def test_cross_family(self):
        with tempfile.TemporaryDirectory() as folder:
            for index, adapter in enumerate(self.models):
                for split in ("train", "dev"):
                    capture(
                        adapter,
                        {"rows": self.rows},
                        split,
                        {"model": index},
                        output=Path(folder) / f"{index}-{split}.npz",
                    )
            with (
                np.load(Path(folder) / "0-train.npz") as train,
                np.load(Path(folder) / "0-dev.npz") as a,
                np.load(Path(folder) / "1-dev.npz") as b,
            ):
                self.assertEqual(len(domain_probe(train, a)), 2)
                self.assertEqual(compare(a, b).shape, (2, 2))
                with self.assertRaises(ValueError):
                    compare(a, dict(b, ids=b["ids"][::-1]))

    def test_effects(self):
        clean = dict(
            model="one",
            split="dev",
            ids=["x", "y", "z"],
            domains=np.array(["A", "B", "A"]),
            zero_mlp=-1,
            cohort="same",
            bits_per_byte=np.array([2.0, 2.0, 2.0]),
        )
        changed = dict(clean, zero_mlp=0, bits_per_byte=np.array([3.0, 1.0, 5.0]))
        self.assertEqual(effects(clean, changed), {"A": 2.0, "B": -1.0})
        with self.assertRaises(ValueError):
            effects(clean, dict(changed, model="two"))

    def test_geometry(self):
        x = np.random.default_rng(42).normal(size=(12, 2, 7))
        np.testing.assert_allclose(np.diag(layer_cka(x, 3 * x[:, :, ::-1] + 1)), 1)
        with self.assertRaises(ValueError):
            layer_cka(x, np.zeros_like(x))
