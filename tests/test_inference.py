"""Single-pass collection tests using tiny checkpoints and simulated CUDA pressure."""

import json
import tomllib
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest.mock import Mock, patch

import numpy as np
import torch
from test_pipeline import adapters

from math_circuits.batching import InferenceConfig
from math_circuits.cli import main
from math_circuits.inference import _run_pair, capture, schedule
from math_circuits.models import CaptureConfig


class Inference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.output = Path(folder.name) / "dev.npz"
        self.adapter = next(adapters())
        self.rows = [
            dict(
                id=str(i),
                prompt="abc",
                proof="z" * n,
                domain="A",
                filename=f"{i}.lean",
                split="dev",
            )
            for i, n in enumerate([5, 1, 4, 2])
        ]

    def collect(self, **kwargs):
        return capture(
            self.adapter, {"rows": self.rows}, "dev", {}, output=self.output, **kwargs
        )

    def test_oom_and_resume(self):
        forward = self.adapter.observe_batch
        calls = []

        def constrained(batch, **kwargs):
            calls.append([e.index for e in batch])
            if len(batch) > 2:
                raise torch.cuda.OutOfMemoryError()
            if batch[0].index == 2:
                raise RuntimeError("interrupted")
            return forward(batch, **kwargs)

        with (
            patch.object(self.adapter, "observe_batch", side_effect=constrained),
            self.assertWarns(UserWarning),
            self.assertRaisesRegex(RuntimeError, "interrupted"),
        ):
            self.collect()
        self.assertEqual(calls, [[1, 3, 2, 0], [1, 3], [2, 0]])
        self.assertFalse(self.output.exists())
        with self.assertRaisesRegex(ValueError, "signature"):
            self.collect(resume=True, zero_mlp=0)
        with patch.object(self.adapter, "observe_batch", wraps=forward) as observe:
            result = self.collect(resume=True)
            self.collect(resume=True)
            observe.assert_called_once()
            self.assertEqual([e.index for e in observe.call_args.args[0]], [2, 0])
        self.assertEqual(result["ids"], ["0", "1", "2", "3"])
        self.assertEqual(result["tokens"], (6, 2, 5, 3))

    def test_singleton_oom_propagates(self):
        with (
            patch.object(
                self.adapter, "observe_batch", side_effect=torch.cuda.OutOfMemoryError
            ) as observe,
            self.assertRaises(torch.cuda.OutOfMemoryError),
        ):
            self.collect(inference=InferenceConfig(max_batch_size=1))
        observe.assert_called_once()
        self.assertFalse(self.output.exists())

    def test_collect_reuses_models(self):
        config = tomllib.loads(Path("configs/algebra.toml").read_text())
        manifest = self.output.parent / "cohort.json"
        rows = [*self.rows, dict(self.rows[0], id="train", split="train")]
        manifest.write_text(json.dumps(dict(config=config["cohort"], rows=rows)))
        args = [
            "proof-tree",
            "--no-tracking",
            "collect",
            str(manifest),
            str(self.output.parent),
            "--models",
            "qwen",
            "olmo",
            "--splits",
            "dev",
            "train",
        ]
        with (
            patch("sys.argv", args),
            patch(
                "math_circuits.models.load_model",
                side_effect=[(a.model, a.tokeniser) for a in adapters()],
            ) as load,
        ):
            main()
            self.assertEqual(load.call_count, 2)
        for name, width in [("qwen", 16), ("olmo", 24)]:
            for split, count in [("dev", 4), ("train", 1)]:
                with np.load(self.output.parent / f"{name}-{split}.npz") as result:
                    self.assertEqual(result["states"].shape, (count, 2, width))
            self.assertFalse((self.output.parent / f"{name}-test.npz").exists())

    def test_parallel_and_concurrent_workers(self):
        for mode, devices in [
            ("concurrent", ["cuda:0"]),
            ("parallel", ["cuda:0", "cuda:1"]),
        ]:
            barrier = Barrier(2, timeout=5)
            calls = []

            def run(name, adapter, retry):
                calls.append((name, retry))
                barrier.wait()

            models = list(adapters())
            for adapter in models:
                adapter.model.to = Mock()
            with (
                patch(
                    "math_circuits.models.load_model",
                    side_effect=[(a.model, a.tokeniser) for a in models],
                ),
                patch("torch.cuda.device", return_value=nullcontext()),
                patch("torch.cuda.Stream"),
                patch("torch.cuda.stream", return_value=nullcontext()),
                patch("torch.cuda.empty_cache"),
                patch("torch.cuda.mem_get_info", return_value=(70 << 30, 80 << 30)),
            ):
                schedule(
                    ["a", "b"],
                    devices,
                    mode,
                    {"a": {}, "b": {}},
                    run,
                    InferenceConfig(),
                    CaptureConfig(),
                )
            self.assertCountEqual(calls, [("a", False), ("b", False)])

    def test_pressure_falls_back_to_sequential(self):
        models = list(adapters())
        for adapter in models:
            adapter.model.to = Mock()
        run = Mock()
        with (
            patch("torch.cuda.device", return_value=nullcontext()),
            patch("torch.cuda.empty_cache"),
            patch("torch.cuda.mem_get_info", return_value=(1, 80 << 30)),
            self.assertWarnsRegex(UserWarning, "headroom"),
        ):
            _run_pair(
                ("a", "b"),
                "cuda:0",
                Mock(side_effect=models),
                run,
                InferenceConfig(),
                CaptureConfig(),
            )
        self.assertEqual([call.args[0] for call in run.call_args_list], ["a", "b"])

    def test_retry_only_failed_worker(self):
        calls = []

        def run(name, adapter, retry):
            calls.append((name, retry))
            if name == "a" and not retry:
                raise torch.cuda.OutOfMemoryError()

        models = list(adapters())
        for adapter in models:
            adapter.model.to = Mock()
        with (
            patch("torch.cuda.device", return_value=nullcontext()),
            patch("torch.cuda.Stream"),
            patch("torch.cuda.stream", return_value=nullcontext()),
            patch("torch.cuda.empty_cache"),
            patch("torch.cuda.mem_get_info", return_value=(70 << 30, 80 << 30)),
            self.assertWarnsRegex(UserWarning, "retrying"),
        ):
            _run_pair(
                ("a", "b"),
                "cuda:0",
                Mock(side_effect=[*models, models[0]]),
                run,
                InferenceConfig(),
                CaptureConfig(),
            )
        self.assertCountEqual(calls, [("a", False), ("b", False), ("a", True)])
