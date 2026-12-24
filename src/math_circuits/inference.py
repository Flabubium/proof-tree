"""Schedule instrumented forwards independently of persistent shard order."""

import hashlib
import json
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from itertools import batched
from threading import Lock

import torch

from .batching import InferenceConfig, batches, encode
from .models import CaptureConfig, DenseAdapter
from .storage import ShardWriter, StorageConfig


def _forward(adapter, examples, writer, config, zero_mlp):
    try:
        observations = adapter.observe_batch(examples, config=config, zero_mlp=zero_mlp)
    except torch.cuda.OutOfMemoryError:
        if len(examples) == 1:
            raise
    else:
        writer.submit(list(zip((e.index for e in examples), observations, strict=True)))
        return

    # Leave the exception handler first: its traceback holds the failed buffers.
    middle = len(examples) // 2
    warnings.warn(
        f"Out of device memory; splitting batch of {len(examples)}", stacklevel=2
    )
    for part in (examples[:middle], examples[middle:]):
        _forward(adapter, part, writer, config, zero_mlp)


def capture(
    adapter,
    manifest,
    split,
    model,
    zero_mlp=None,
    *,
    output,
    config=None,
    inference=InferenceConfig(),
    storage=StorageConfig(),
    resume=False,
):
    """Capture one split, preserving manifest order even after a partial run."""
    config = config or CaptureConfig()
    rows = [row for row in manifest["rows"] if row["split"] == split]
    architecture = adapter.model.config
    if zero_mlp is not None and not 0 <= zero_mlp < len(adapter.blocks):
        raise ValueError("MLP index outside decoder")
    signature = dict(
        cohort=hashlib.sha256(
            json.dumps(manifest, sort_keys=True).encode()
        ).hexdigest(),
        model=json.dumps(model, sort_keys=True),
        split=split,
        zero_mlp=-1 if zero_mlp is None else zero_mlp,
        capture_config=json.dumps(asdict(config), sort_keys=True),
        inference_config=json.dumps(asdict(inference), sort_keys=True),
        attention_backend=str(architecture._attn_implementation),
        dtype=str(adapter.model.dtype),
        layers=len(adapter.blocks),
        hidden_size=architecture.hidden_size,
        intermediate_size=architecture.intermediate_size,
    )
    with ShardWriter(output, rows, signature, storage, resume=resume) as writer:
        examples = [
            encode(
                adapter.tokeniser,
                i,
                row["prompt"],
                " " + row["proof"],
                inference.max_sequence_tokens,
            )
            for i, row in enumerate(rows)
            if i not in writer.completed
        ]
        for batch in list(batches(examples, inference)):
            _forward(adapter, batch, writer, config, zero_mlp)
        return writer.finish()


def _memory_budget(model, inference, capture_config):
    """Estimate resident bytes plus packed activations and vocabulary work space."""
    cfg = model.config
    weights = sum(
        t.numel() * t.element_size() for t in (*model.parameters(), *model.buffers())
    )
    width = 3 * cfg.hidden_size + (
        cfg.intermediate_size if capture_config.mlp_activations else 0
    )
    tokens = min(
        inference.max_batch_tokens,
        inference.max_sequence_tokens * inference.max_batch_size,
    )
    positions = (
        min(tokens, inference.max_batch_size)
        if capture_config.positions == "boundary"
        else tokens
    )
    size = model.dtype.itemsize
    recordings = positions * width * cfg.num_hidden_layers * size
    # Output logits, selected rows, FP32 promotion and cross-entropy workspace.
    scores = tokens * cfg.vocab_size * (2 * size + 8)
    return weights + recordings + scores


def _run_pair(pair, device, load, run, inference, config):
    adapters = {name: load(name, "cpu") for name in pair}
    with torch.cuda.device(device):
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info(device)
        required = sum(
            _memory_budget(a.model, inference, config) for a in adapters.values()
        )
    if required + max(total // 5, 2**31) > free:
        warnings.warn(
            "Insufficient CUDA headroom for both models; running sequentially",
            stacklevel=2,
        )
        for name in pair:
            adapter = adapters.pop(name)
            adapter.model.to(device)
            run(name, adapter, False)
            del adapter
        return

    def worker(name):
        adapter = adapters.pop(name)
        with (
            torch.cuda.device(device),
            torch.cuda.stream(torch.cuda.Stream(device=device)),
        ):
            started = False
            try:
                adapter.model.to(device)
                started = True
                run(name, adapter, False)
            except torch.cuda.OutOfMemoryError:
                # Discard the partially moved model, not any completed shards.
                return name, started
        return None

    with ThreadPoolExecutor(2) as pool:
        retries = list(pool.map(worker, pair))
    for failed in retries:
        if failed is not None:
            name, started = failed
            warnings.warn(f"CUDA memory exhausted; retrying {name} alone", stacklevel=2)
            run(name, load(name, device), started)


def schedule(names, devices, mode, specs, run, inference, config):
    """Load each checkpoint once across splits. Only explicit CUDA devices overlap."""
    from .models import load_model

    # Transformers uses process-wide initialisation contexts during construction.
    loading = Lock()

    def load(name, device):
        with loading:
            return DenseAdapter(
                *load_model(
                    **specs[name],
                    device=device,
                    attention_backend=inference.attention_backend,
                )
            )

    if mode == "sequential":
        if len(devices) != 1:
            raise ValueError("Sequential execution takes one device")
        for name in names:
            run(name, load(name, devices[0]), False)
        return

    devices = [torch.device(d) for d in devices]
    if any(d.type != "cuda" or d.index is None for d in devices):
        raise ValueError(
            "Specify indexed CUDA devices for concurrent or parallel execution"
        )
    if mode == "concurrent" and len(devices) == 1:
        for group in batched(names, 2):
            if len(group) == 1:
                run(group[0], load(group[0], devices[0]), False)
            else:
                _run_pair(group, devices[0], load, run, inference, config)
    elif mode == "parallel" and len(set(devices)) == len(devices) >= 2:

        def worker(i):
            with torch.cuda.device(devices[i]):
                for name in names[i :: len(devices)]:
                    run(name, load(name, devices[i]), False)

        with ThreadPoolExecutor(len(devices)) as pool:
            list(pool.map(worker, range(len(devices))))
    else:
        raise ValueError(
            "Use one GPU for concurrent or distinct GPUs for parallel execution"
        )
