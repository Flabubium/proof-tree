"""Exercise capture storage without a model or network access."""

import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from unittest.mock import Mock, patch

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from math_circuits.models import Observation
from math_circuits.storage import (
    ShardWriter,
    StorageConfig,
    capture,
    load_index,
    read_component,
)


class Storage(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.output = Path(folder.name) / "dev.npz"
        self.directory = self.output.with_name("dev.npz.tensors")
        self.rows = [
            dict(id=str(i), domain="A", filename=f"{i}.lean", split="dev")
            for i in range(2)
        ]
        self.signature = dict(
            cohort="abc",
            model='{"id":"tiny"}',
            split="dev",
            zero_mlp=-1,
            capture_config=json.dumps(
                dict(positions="all", mlp_activations=True, token_nll=True)
            ),
            inference_config='{"batch_size":2}',
            dtype="torch.bfloat16",
            layers=2,
            hidden_size=3,
            intermediate_size=5,
        )

    def writer(self, resume=False, settings=StorageConfig()):
        return ShardWriter(
            self.output, self.rows, self.signature, settings, resume=resume
        )

    def observation(self, i):
        count = 4 + i
        positions = torch.arange(count - 1)
        values = torch.arange(6 * len(positions), dtype=torch.bfloat16).reshape(
            2, -1, 3
        )
        return Observation(
            residuals=values,
            attention_outputs=values + 1,
            mlp_outputs=values + 2,
            mlp_activations=torch.zeros(2, len(positions), 5, dtype=values.dtype),
            token_ids=torch.arange(count),
            offsets=torch.zeros(count, 2, dtype=torch.long),
            positions=positions,
            boundary=1,
            nll=float(count - 2),
            target_bytes=count,
            token_nll=torch.ones(count - 2),
        )

    def test_interrupted_run_rebuilds_in_manifest_order(self):
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with self.writer() as writer:
                self.assertEqual(writer.completed, set())
                writer.submit([(1, self.observation(1))])
                raise RuntimeError("interrupted")
        self.assertFalse(self.output.exists())
        (self.directory / "unfinished.tmp").write_bytes(b"partial")
        with self.assertRaises(FileExistsError), self.writer():
            pass
        with self.writer(True) as writer:
            self.assertEqual(writer.completed, {1})
            with self.assertRaises(ValueError):
                writer.submit([(1, self.observation(1))])
            with self.assertRaisesRegex(ValueError, "missing"):
                writer.finish()
            writer.submit([(0, self.observation(0))])
            result = writer.finish()
        index = load_index(self.output)
        for key, value in self.signature.items():
            self.assertEqual(result[key], value)
        for key, value in result.items():
            np.testing.assert_array_equal(index[key], value)
        self.assertEqual(result["ids"], ["0", "1"])
        self.assertEqual(result["tokens"], (2, 3))
        self.assertEqual(result["states"].dtype, np.float32)
        for i in range(2):
            obs = self.observation(i)
            self.assertEqual(index["bits_per_byte"][i], obs.bits_per_byte)
            np.testing.assert_array_equal(
                index["states"][i], obs.residuals[:, 1].float()
            )
            activation = read_component(index, i, "mlp_outputs")
            np.testing.assert_array_equal(activation.values, obs.mlp_outputs.float())
            self.assertEqual(activation.boundary, 1)

    def test_sync_boundary_and_final_index(self):
        self.signature["capture_config"] = '{"positions":"boundary"}'
        with self.writer(settings=StorageConfig(async_write=False)) as writer:
            batch = []
            for i in range(2):
                obs = self.observation(i)
                batch.append(
                    (
                        i,
                        replace(
                            obs,
                            positions=torch.tensor([1]),
                            residuals=obs.residuals[:, 1:2],
                            attention_outputs=obs.attention_outputs[:, 1:2],
                            mlp_outputs=obs.mlp_outputs[:, 1:2],
                            token_nll=None,
                            mlp_activations=None,
                        ),
                    )
                )
            writer.submit(batch)
            self.assertEqual(writer.completed, {0, 1})
            result = writer.finish()
        self.assertEqual(result["states"].shape, (2, 2, 3))
        original = self.output.stat()
        with self.assertRaises(FileExistsError), self.writer():
            pass
        with self.writer(True) as writer:
            self.assertEqual(writer.completed, {0, 1})
            np.testing.assert_array_equal(writer.finish()["states"], result["states"])
        self.assertEqual(self.output.stat().st_mtime_ns, original.st_mtime_ns)
        np.savez(self.output, **dict(result, cohort="other"))
        with self.assertRaisesRegex(ValueError, "cohort"), self.writer(True):
            pass
        (self.output.parent / result["shards"][0]).unlink()
        with self.assertRaisesRegex(ValueError, "missing"), self.writer(True):
            pass

    def test_reject_mismatched_or_damaged_shard(self):
        with self.writer() as writer:
            writer.submit([(0, self.observation(0))])
        path = self.directory / "000000.safetensors"
        with patch.dict(self.signature, inference_config="{}"):
            with self.assertRaisesRegex(ValueError, "signature"), self.writer(True):
                pass
        with safe_open(path, framework="pt") as shard:
            metadata = shard.metadata()
        tensors = {k: v.clone() for k, v in load_file(path).items()}
        for changes, info in [
            ({}, {"id": "wrong"}),
            ({}, {"nll": "nan"}),
            ({}, {"tokens": "1"}),
            ({"positions": torch.tensor([0, 1, 1])}, {}),
            ({"offsets": torch.zeros(3, 2, dtype=torch.long)}, {}),
            ({"mlp_activations": torch.zeros(2, 3, 4, dtype=torch.bfloat16)}, {}),
            ({"attention_outputs": tensors["attention_outputs"].float()}, {}),
            ({"residuals": tensors["residuals"][:1]}, {}),
            ({"token_nll": torch.ones(3)}, {}),
        ]:
            with self.subTest(fields=list(changes), metadata=info):
                save_file(tensors | changes, path, metadata=metadata | info)
                with self.assertRaises(ValueError), self.writer(True):
                    pass
        path.write_bytes(b"partial")
        with self.assertRaises(ValueError), self.writer(True):
            pass
        self.assertFalse(self.output.exists())

    def test_lock_and_submission_checks(self):
        with self.writer() as writer:
            with self.assertRaisesRegex(RuntimeError, "locked"), self.writer(True):
                pass
            item = (0, self.observation(0))
            for batch in ([item, item], [(-1, item[1])], [(2, item[1])]):
                with self.assertRaises(ValueError):
                    writer.submit(batch)
            writer.submit([item])
            with self.assertRaises(ValueError):
                writer.submit([item])
        with self.writer(True) as writer:
            self.assertEqual(writer.completed, {0})

    def test_no_overwrite_on_publication_races(self):
        path = self.directory / "000000.safetensors"
        with self.assertRaises(FileExistsError), self.writer() as writer:
            path.write_bytes(b"existing")
            writer.submit([(0, self.observation(0))])
            writer.finish()
        self.assertEqual(path.read_bytes(), b"existing")
        path.unlink()
        with self.writer(True) as writer:
            writer.submit([(i, self.observation(i)) for i in range(2)])
            self.output.write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                writer.finish()
        self.assertEqual(self.output.read_bytes(), b"existing")
        self.assertFalse(list(self.output.parent.rglob("*.tmp")))

    def test_background_error_leaves_only_complete_shards(self):
        with self.writer() as writer:
            bad = replace(self.observation(1), positions=torch.tensor([0]))
            writer.submit([(0, self.observation(0)), (1, bad)])
            with self.assertRaisesRegex(ValueError, "positions"):
                writer.finish()
        self.assertFalse(self.output.exists())
        with self.writer(True) as writer:
            self.assertEqual(writer.completed, {0})

    def test_pending_batch_limit(self):
        with self.assertRaises(ValueError):
            StorageConfig(writer_threads=0)
        with self.assertRaises(ValueError):
            StorageConfig(max_pending_batches=0)
        started, release, submitted = Event(), Event(), Event()

        def slow_save(*args, **kwargs):
            started.set()
            if not release.wait(5):
                raise TimeoutError
            save_file(*args, **kwargs)

        def submit_second():
            writer.submit([(1, self.observation(1))])
            submitted.set()

        with (
            patch("safetensors.torch.save_file", slow_save),
            self.writer(settings=StorageConfig(max_pending_batches=1)) as writer,
        ):
            writer.submit([(0, self.observation(0))])
            self.assertTrue(started.wait(5))
            thread = Thread(target=submit_second)
            thread.start()
            try:
                self.assertFalse(submitted.wait(0.1))
            finally:
                release.set()
                thread.join(5)
            self.assertTrue(submitted.is_set())
            writer.finish()

    def test_lazy_compatibility_wrapper(self):
        inference = Mock()
        with patch.dict(sys.modules, {"math_circuits.inference": inference}):
            self.assertIs(
                capture(1, output=self.output), inference.capture.return_value
            )
            inference.capture.assert_called_once_with(1, output=self.output)
