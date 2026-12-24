"""Write captures and read individual activation components."""

import json
import math
import os
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass, fields
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np

COMPONENTS = ("residuals", "attention_outputs", "mlp_outputs", "mlp_activations")


def load_index(path):
    """Keep the index location for resolving its relative shard paths."""
    with np.load(path) as archive:
        return dict(archive, _root=Path(path).resolve().parent)


@dataclass(frozen=True)
class Activation:
    values: np.ndarray
    positions: np.ndarray
    token_ids: np.ndarray
    boundary: int


def read_component(index, i, component):
    """Read only the selected component and its alignment metadata."""
    from safetensors import safe_open

    if component not in COMPONENTS:
        raise ValueError(f"Unknown component: {component}")
    if "_root" not in index or "shards" not in index:
        raise ValueError(
            "This analysis needs a shard index opened with load_index(path)"
        )
    path = index["_root"] / index["shards"][i]
    with safe_open(path, framework="pt", device="cpu") as shard:
        if (shard.metadata() or {}).get("id") != index["ids"][i]:
            raise ValueError(f"Mismatched shard ID: {path}")
        if component not in shard.keys():
            raise ValueError(f"{component} was not captured in {path}")
        positions = shard.get_tensor("positions").numpy()
        ids = shard.get_tensor("token_ids").numpy()
        boundary = int(shard.get_tensor("boundary"))
        values = shard.get_tensor(component).float().numpy()
    if (
        values.ndim != 3
        or positions.ndim != 1
        or values.shape[1] != len(positions)
        or ids.ndim != 1
        or not 0 <= boundary < len(ids) - 1
        or not np.any(positions == boundary)
        or np.any(np.diff(positions) <= 0)
        or positions[0] < 0
        or positions[-1] >= len(ids) - 1
    ):
        raise ValueError(f"Invalid activation shape or positions in {path}")
    return Activation(values, positions, ids, boundary)


def capture(*args, **kwargs):
    """Compatibility entry point; offline readers need not import inference."""
    from .inference import capture

    return capture(*args, **kwargs)


@dataclass(frozen=True)
class StorageConfig:
    async_write: bool = True
    writer_threads: int = 2
    max_pending_batches: int = 2

    def __post_init__(self):
        for name in ("writer_threads", "max_pending_batches"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")


@contextmanager
def _publish(path):
    # A same-directory hard link makes the complete file visible in one step,
    # failing rather than replacing a destination created in the meantime.
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
    try:
        yield temporary
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class ShardWriter:
    """Single producer with bounded batches. Submitted observations must not change."""

    def __init__(
        self, output, rows, signature, settings=StorageConfig(), *, resume=False
    ):
        self.output = Path(output)
        self.directory = self.output.with_name(self.output.name + ".tensors")
        self.rows = list(rows)
        if not self.rows:
            raise ValueError("Empty split")
        self.signature = {"zero_mlp": -1, **signature}
        self.run = json.dumps(self.signature, sort_keys=True, allow_nan=False)
        self.config = json.loads(signature["capture_config"])
        self.settings = settings
        self.resume = resume
        self.completed = set()
        self._submitted = set()
        self._pending = set()
        self._records = {}
        self._pool = None
        self._lock = None
        self._result = None

    def _path(self, i):
        return self.directory / f"{i:06d}.safetensors"

    def __enter__(self):
        import fcntl

        if self._lock is not None:
            raise RuntimeError("Writer already used")
        if self.output.exists():
            if not self.resume:
                raise FileExistsError(self.output)
            if not self.directory.is_dir():
                raise ValueError("Existing index has no shard directory")
        self.directory.mkdir(parents=True, exist_ok=self.resume)
        # Lock the directory itself: no stale lock file after a crash or unlink race.
        self._lock = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            try:
                fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f"Capture already locked: {self.output}") from error
            if self.resume:
                self._recover()
            if self.settings.async_write and self._result is None:
                self._pool = ThreadPoolExecutor(self.settings.writer_threads)
            return self
        except BaseException:
            os.close(self._lock)
            self._lock = -1
            raise

    def __exit__(self, exc_type, exc, traceback):
        assert self._lock is not None
        try:
            if self._pool is not None:
                self._pool.shutdown(wait=True)
                if exc_type is None:
                    self._drain()
        finally:
            os.close(self._lock)
            self._lock = -1

    def _recover(self):
        for path in self.directory.glob("*.safetensors"):
            if not path.stem.isdecimal():
                raise ValueError(f"Unexpected shard: {path}")
            i = int(path.stem)
            if i >= len(self.rows) or path != self._path(i) or path.is_symlink():
                raise ValueError(f"Unexpected shard: {path}")
            self._records[i] = self._read(i, path)
            self.completed.add(i)
        self._submitted.update(self.completed)
        if self.output.exists():
            result = self._index()
            with np.load(self.output) as archive:
                for key, value in result.items():
                    if key not in archive or not np.array_equal(archive[key], value):
                        raise ValueError(f"Mismatched index field: {key}")
            self._result = result

    def _read(self, i, path):
        from safetensors import SafetensorError, safe_open

        try:
            with safe_open(path, framework="pt", device="cpu") as shard:
                metadata = shard.metadata() or {}
                if (
                    metadata.get("signature") != self.run
                    or metadata.get("id") != self.rows[i]["id"]
                    or metadata.get("index") != str(i)
                ):
                    raise ValueError("Mismatched signature, ID or index")
                nll = float(metadata["nll"])
                size = int(metadata["target_bytes"])
                tokens = int(metadata["tokens"])
                if not math.isfinite(nll) or nll < 0 or size <= 0 or tokens <= 0:
                    raise ValueError("Invalid proof scores")
                state = self._boundary_state(shard, tokens)
                return state, nll, tokens, size
        except (SafetensorError, KeyError, ValueError, OverflowError) as error:
            raise ValueError(f"Invalid shard {path}: {error}") from error

    def _boundary_state(self, shard, tokens):
        import torch

        # SafeTensors maps the data; only positions and the boundary slice need reading.
        data = {name: shard.get_tensor(name) for name in shard.keys()}
        ids = data["token_ids"]
        boundary = data["boundary"]
        if (
            ids.ndim != 1
            or boundary.ndim != 0
            or data["offsets"].shape != (len(ids), 2)
            or any(
                data[k].dtype not in (torch.int32, torch.int64)
                for k in ("token_ids", "offsets", "boundary", "positions")
            )
        ):
            raise ValueError("Invalid token alignment")
        boundary = int(boundary)
        if boundary < 0 or boundary + tokens + 1 != len(ids):
            raise ValueError("Invalid boundary or target length")
        mode = self.config.get("positions", "all")
        start = boundary if mode == "boundary" else 0
        stop = len(ids) - 1 if mode == "all" else boundary + 1
        if not torch.equal(data["positions"], torch.arange(start, stop)):
            raise ValueError("Invalid captured positions")
        expected = {"token_ids", "offsets", "boundary", "positions"}
        for name in COMPONENTS:
            expanded = name == "mlp_activations"
            if expanded and not self.config.get(name):
                continue
            expected.add(name)
            width = self.signature["intermediate_size" if expanded else "hidden_size"]
            shape = (self.signature["layers"], stop - start, width)
            tensor = data[name]
            if tensor.shape != shape or str(tensor.dtype).removeprefix(
                "torch."
            ) != self.signature["dtype"].removeprefix("torch."):
                raise ValueError(f"Invalid {name} shape or dtype")
        if self.config.get("token_nll"):
            expected.add("token_nll")
            losses = data["token_nll"]
            if losses.shape != (tokens,) or not losses.is_floating_point():
                raise ValueError("Invalid token_nll")
        if data.keys() != expected:
            raise ValueError("Unexpected tensors")
        return data["residuals"][:, boundary - start].float().numpy().copy()

    def _write_batch(self, batch):
        import torch
        from safetensors.torch import save_file

        records = {}
        for i, obs in batch:
            tensors = {
                field.name: value.contiguous()
                for field in fields(obs)
                if isinstance(value := getattr(obs, field.name), torch.Tensor)
            }
            tensors["boundary"] = torch.tensor(obs.boundary)
            metadata = dict(
                signature=self.run,
                index=str(i),
                id=self.rows[i]["id"],
                nll=str(obs.nll),
                target_bytes=str(obs.target_bytes),
                tokens=str(obs.tokens),
            )
            with _publish(self._path(i)) as temporary:
                save_file(tensors, temporary, metadata=metadata)
                records[i] = self._read(i, temporary)
        return records

    def _drain(self, *, one=False):
        while self._pending:
            done, _ = wait(self._pending, return_when=FIRST_COMPLETED)
            for future in done:
                self._pending.remove(future)
                records = future.result()
                self._records.update(records)
                self.completed.update(records)
            if one:
                break

    def submit(self, batch):
        if self._lock in (None, -1) or self._result is not None:
            raise RuntimeError("Writer is not accepting batches")
        batch = list(batch)
        indices = set()
        for i, _ in batch:
            if type(i) is not int or not 0 <= i < len(self.rows):
                raise ValueError(f"Invalid shard index: {i}")
            if i in indices or i in self._submitted:
                raise ValueError(f"Duplicate shard index: {i}")
            indices.add(i)
        if self._pool is None:
            self._records.update(self._write_batch(batch))
            self.completed.update(indices)
        else:
            if len(self._pending) >= self.settings.max_pending_batches:
                self._drain(one=True)
            self._pending.add(self._pool.submit(self._write_batch, batch))
        self._submitted.update(indices)

    def _index(self) -> dict[str, Any]:
        if len(self._records) != len(self.rows):
            raise ValueError("Incomplete capture: missing shards")
        indices = range(len(self.rows))
        states, nll, tokens, sizes = zip(*(self._records[i] for i in indices))
        return dict(
            **self.signature,
            shards=[
                str(self._path(i).relative_to(self.output.parent)) for i in indices
            ],
            ids=[r["id"] for r in self.rows],
            domains=[r["domain"] for r in self.rows],
            files=[r["filename"] for r in self.rows],
            states=np.stack(states),
            nll=nll,
            tokens=tokens,
            target_bytes=sizes,
            bits_per_byte=tuple(n / (s * math.log(2)) for n, s in zip(nll, sizes)),
        )

    def finish(self) -> dict[str, Any]:
        if self._lock in (None, -1):
            raise RuntimeError("Writer is not open")
        if self._result is None:
            self._drain()
            result = self._index()
            with _publish(self.output) as temporary:
                with temporary.open("wb") as file:
                    np.savez(file, **result)
            self._result = result
        return self._result
