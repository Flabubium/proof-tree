"""Write captures and read individual activation components."""

import hashlib
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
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


def capture(adapter, manifest, split, model, zero_mlp=None, *, output, config=None):
    """Write one native-precision shard per example and a boundary-only index."""
    import torch
    from safetensors.torch import save_file

    from .models import CaptureConfig

    config = config or CaptureConfig()
    if output.exists():
        raise FileExistsError(output)
    rows = [r for r in manifest["rows"] if r["split"] == split]
    if not rows:
        raise ValueError("Empty split")
    directory = output.with_name(output.name + ".tensors")
    directory.mkdir(parents=True)
    states, scores, shards = [], [], []
    for i, row in enumerate(rows):
        obs = adapter.observe(
            row["prompt"], " " + row["proof"], zero_mlp=zero_mlp, config=config
        )
        path = directory / f"{i:06d}.safetensors"
        tensors = {
            field.name: value
            for field in fields(obs)
            if isinstance(value := getattr(obs, field.name), torch.Tensor)
        }
        tensors["boundary"] = torch.tensor(obs.boundary)
        save_file(tensors, path, metadata={"id": row["id"]})
        shards.append(str(path.relative_to(output.parent)))
        boundary = obs.boundary - int(obs.positions[0])
        states.append(obs.residuals[:, boundary].float().numpy().copy())
        scores.append((obs.nll, obs.bits_per_byte, obs.tokens, obs.target_bytes))
        del obs, tensors
    nll, bpb, tokens, target_bytes = zip(*scores)
    result: dict[str, Any] = dict(
        capture_config=json.dumps(asdict(config), sort_keys=True),
        shards=shards,
        cohort=hashlib.sha256(
            json.dumps(manifest, sort_keys=True).encode()
        ).hexdigest(),
        model=json.dumps(model, sort_keys=True),
        split=split,
        zero_mlp=-1 if zero_mlp is None else zero_mlp,
        ids=[r["id"] for r in rows],
        domains=[r["domain"] for r in rows],
        files=[r["filename"] for r in rows],
        states=np.stack(states),
        nll=nll,
        bits_per_byte=bpb,
        tokens=tokens,
        target_bytes=target_bytes,
    )
    with output.open("xb") as out:
        np.savez(out, **result)
    return result
