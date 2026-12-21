"""Explicit single-model runs. No implicit model download or GPU selection."""

import argparse
import json
import tomllib
from pathlib import Path

import numpy as np

from .analysis import activation_effects, compare, domain_probe, effects
from .representations import POOLINGS
from .storage import COMPONENTS, capture, load_index


def prepare(config):
    from .data import MathlibDataset, cohort

    params = config["cohort"].copy()
    dataset = MathlibDataset(
        params.pop("dataset_name"), revision=params.pop("revision")
    )
    rows = cohort(dataset.load(), **params)
    return {"config": config["cohort"], "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/algebra.toml"))
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser(
        "prepare", help="Build a shared file-separated pilot cohort"
    )
    prep.add_argument("output", type=Path)
    run = commands.add_parser(
        "capture", help="Load one checkpoint and score the chosen split"
    )
    run.add_argument("manifest", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--model", required=True)
    run.add_argument("--device", default="cpu")
    run.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    run.add_argument(
        "--zero-mlp", type=int, help="Zero-based block index at the last prompt token"
    )
    for name, labels, help_text in [
        ("compare", ("left", "right"), "Layerwise CKA"),
        ("probe", ("train", "dev"), "Development macro F1"),
        ("effects", ("clean", "changed"), "Paired proof loss statistics by domain"),
        (
            "activation-effects",
            ("clean", "changed"),
            "Per-example activation changes as JSON Lines",
        ),
    ]:
        sub = commands.add_parser(name, help=help_text)
        for label in labels:
            sub.add_argument(label, type=Path)
        if name in ("compare", "activation-effects"):
            sub.add_argument("--component", choices=COMPONENTS, default="residuals")
        if name == "compare":
            sub.add_argument("--pooling", choices=POOLINGS, default="boundary")
    args = parser.parse_args()
    if args.command == "effects":
        with np.load(args.clean) as a, np.load(args.changed) as b:
            stats = effects(a, b, detailed=True)
            means = {d: s["mean"] for d, s in stats.items()}
            print(json.dumps({"delta_bits_per_byte": means, "statistics": stats}))
        return
    if args.command == "activation-effects":
        for row in activation_effects(
            load_index(args.clean), load_index(args.changed), component=args.component
        ):
            # A zero vector has no direction; emit JSON null rather than NaN.
            cosine = np.asarray(row["cosine"], dtype=float)
            nullable = cosine.astype(object)
            nullable[np.isnan(cosine)] = None
            row["cosine"] = nullable
            print(
                json.dumps(row, default=lambda array: array.tolist(), allow_nan=False)
            )
        return
    if args.command == "compare":
        matrix = compare(
            load_index(args.left),
            load_index(args.right),
            component=args.component,
            pooling=args.pooling,
        )
        print(
            json.dumps(
                {
                    "cka": matrix.tolist(),
                    "component": args.component,
                    "pooling": args.pooling,
                }
            )
        )
        return
    if args.command == "probe":
        with np.load(args.train) as a, np.load(args.dev) as b:
            print(json.dumps({"macro_f1": domain_probe(a, b)}))
        return

    config = tomllib.loads(args.config.read_text())
    if args.output.exists():
        parser.error("Use a new output path; existing files will not be replaced")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "prepare":
        manifest = prepare(config)
        with args.output.open("x") as out:
            json.dump(manifest, out, ensure_ascii=False, indent=2)
        print(f"Prepared {len(manifest['rows'])} examples")
        return

    spec = config["models"].get(args.model)
    if not spec or spec.get("deferred"):
        parser.error("Unknown model or unsupported architecture; see the model config")
    manifest = json.loads(args.manifest.read_text())
    if manifest["config"] != config["cohort"]:
        parser.error("Manifest and cohort configuration differ")
    from .models import CaptureConfig, DenseAdapter, load_model

    settings = CaptureConfig(**config.get("capture", {}))
    adapter = DenseAdapter(*load_model(**spec, device=args.device))
    result = capture(
        adapter,
        manifest,
        args.split,
        spec,
        args.zero_mlp,
        output=args.output,
        config=settings,
    )
    print(
        "States:",
        result["states"].shape,
        "mean bits/byte:",
        np.mean(result["bits_per_byte"]),
    )
