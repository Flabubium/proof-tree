"""Offline checks for component selection, pooling and paired interventions."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file

from math_circuits.analysis import activation_effects, compare, effects
from math_circuits.cli import main
from math_circuits.representations import POOLINGS, pooled_states
from math_circuits.storage import COMPONENTS, load_index


class Analysis(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.clean = self.make_capture("clean")
        self.changed = self.make_capture("changed", intervention=0)

    def make_capture(self, name, intervention=-1, width=2, mode="all", shift=0):
        paths, states = [], []
        for i in range(3):
            path = self.root / f"{name}-{i}.safetensors"
            positions = torch.arange(4 + i) if mode == "all" else torch.tensor([1])
            values = (
                torch.arange(2 * (4 + i) * width).reshape(2, 4 + i, width).float()
                + 1
                + i
            )
            states.append(values[:, 1].numpy())
            tensors = dict(
                boundary=torch.tensor(1),
                positions=positions,
                token_ids=torch.arange(5 + i) + shift,
            )
            for j, component in enumerate(COMPONENTS):
                tensors[component] = (values[:, positions] + j).bfloat16()
            if intervention == 0:
                tensors["mlp_outputs"][0, positions == 1] = 0
            save_file(tensors, path, metadata={"id": str(i)})
            paths.append(path.name)
        output = self.root / f"{name}.npz"
        np.savez(
            output,
            cohort="same",
            split="dev",
            ids=["0", "1", "2"],
            model="example",
            files=["a", "b", "c"],
            domains=["A", "A", "B"],
            shards=paths,
            zero_mlp=intervention,
            states=np.stack(states),
            bits_per_byte=np.array([2.0, 3.0, 4.0])
            if intervention < 0
            else np.array([3.0, 2.0, 6.0]),
        )
        return load_index(output)

    def test_pooling_and_cross_model_alignment(self):
        other = self.make_capture("other", width=3, shift=1)
        for component in COMPONENTS:
            for pooling in POOLINGS:
                matrix = compare(
                    self.clean, other, component=component, pooling=pooling
                )
                self.assertEqual(matrix.shape, (2, 2))
        for pooling, expected in [
            ("boundary", 4),
            ("prompt_mean", 3),
            ("proof_mean", 7),
            ("all_mean", 5),
        ]:
            self.assertEqual(
                pooled_states(self.clean, "attention_outputs", pooling)[0, 0, 0],
                expected,
            )

    def test_incomplete_spans_and_shard_ids(self):
        partial = self.make_capture("partial", mode="boundary")
        for pooling in ("prompt_mean", "proof_mean", "all_mean"):
            with self.assertRaisesRegex(ValueError, "non-empty span"):
                compare(self.clean, partial, pooling=pooling)
        partial["shards"] = partial["shards"][::-1]
        compare(self.clean, partial)  # Fast path needs no shards.
        with self.assertRaisesRegex(ValueError, "shard ID"):
            compare(self.clean, partial, component="mlp_outputs")

    def test_paired_metrics(self):
        row = next(
            activation_effects(self.clean, self.changed, component="mlp_outputs")
        )
        self.assertEqual(row["absolute"].shape, (2, 4))
        self.assertAlmostEqual(float(row["absolute"][0, 1]), np.sqrt(61), places=5)
        self.assertEqual(row["relative"][0, 1], 1.0)
        self.assertTrue(np.isnan(row["cosine"][0, 1]))
        np.testing.assert_allclose(row["cosine"][1], 1, atol=1e-6)
        for kw in [dict(mode="boundary"), dict(shift=1), dict(width=3)]:
            bad = self.make_capture("bad", intervention=0, **kw)
            with self.assertRaisesRegex(ValueError, "Unaligned"):
                next(activation_effects(self.clean, bad))

    def test_statistics(self):
        stats = effects(self.clean, self.changed, detailed=True)
        self.assertEqual(stats["A"]["deltas"], [1, -1])
        self.assertEqual(stats["A"]["fraction_positive"], 0.5)
        self.assertAlmostEqual(stats["A"]["std"], np.sqrt(2))
        self.assertIsNone(stats["B"]["std"])
        self.assertIsNone(stats["A"]["ci95"])
        clean = dict(
            self.clean,
            ids=np.arange(10),
            files=np.arange(10),
            domains=["A"] * 10,
            bits_per_byte=np.ones(10),
        )
        changed = dict(clean, zero_mlp=0, bits_per_byte=np.zeros(10))
        self.assertEqual(
            effects(clean, changed, detailed=True)["A"]["ci95"], [-1.0, -1.0]
        )

    def test_commands(self):
        def run(command, *options):
            argv = [
                "proof-tree",
                command,
                str(self.root / "clean.npz"),
                str(self.root / "changed.npz"),
                *options,
            ]
            with (
                patch("sys.argv", argv),
                patch("math_circuits.cli.tracked_run") as tracking,
                redirect_stdout(io.StringIO()) as out,
            ):
                main()
                tracking.assert_not_called()
            return [json.loads(line) for line in out.getvalue().splitlines()]

        self.assertEqual(run("effects")[0]["delta_bits_per_byte"], {"A": 0, "B": 2})
        self.assertEqual(len(run("compare", "--pooling", "prompt_mean")[0]["cka"]), 2)
        rows = run("activation-effects", "--component", "mlp_outputs")
        self.assertEqual(len(rows), 3)
        self.assertIsNone(rows[0]["cosine"][0][1])
