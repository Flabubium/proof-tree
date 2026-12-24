"""Capture explicitly selected checkpoints and analyse stored observations."""

import argparse
import json
import tomllib
from pathlib import Path

import numpy as np

from .analysis import activation_effects, compare, domain_probe, effects
from .representations import POOLINGS
from .storage import COMPONENTS, StorageConfig, load_index
from .tracking import tracked_run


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
    parser.add_argument(
        "--no-tracking", action="store_true", help="Skip MLflow for this command"
    )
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
    multi = commands.add_parser("collect", help="Reuse each checkpoint across splits")
    multi.add_argument("manifest", type=Path)
    multi.add_argument(
        "output", type=Path, help="Directory for MODEL-SPLIT.npz indices"
    )
    multi.add_argument("--models", nargs="+", required=True)
    multi.add_argument(
        "--splits", nargs="+", choices=["train", "dev", "test"], default=["dev"]
    )
    multi.add_argument("--devices", nargs="+", default=["cpu"])
    multi.add_argument(
        "--execution",
        choices=["sequential", "concurrent", "parallel"],
        default="sequential",
    )
    multi.add_argument("--zero-mlp", type=int)
    for command in (run, multi):
        command.add_argument(
            "--resume", action="store_true", help="Validate and reuse matching shards"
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
        a, b = load_index(args.clean), load_index(args.changed)
        for row in activation_effects(a, b, component=args.component):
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
        a, b = load_index(args.left), load_index(args.right)
        matrix = compare(
            a,
            b,
            component=args.component,
            pooling=args.pooling,
        )
        report = {
            "cka": matrix.tolist(),
            "component": args.component,
            "pooling": args.pooling,
        }
        print(json.dumps(report))
        return
    if args.command == "probe":
        with np.load(args.train) as a, np.load(args.dev) as b:
            scores = domain_probe(a, b)
            print(json.dumps({"macro_f1": scores}))
        return

    config = tomllib.loads(args.config.read_text())
    if args.command != "prepare":
        collect(args, parser, config)
        return
    with tracked_run(args.command, enabled=not args.no_tracking) as tracker:
        if args.output.exists():
            parser.error("Use a new output path; existing files will not be replaced")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if tracker:
            tracker.params(config["cohort"])
            tracker.params({"output": args.output})
        manifest = prepare(config)
        with args.output.open("x") as out:
            json.dump(manifest, out, ensure_ascii=False, indent=2)
        if tracker:
            tracker.artifact("cohort.json", manifest)
            tracker.metrics({"examples": len(manifest["rows"])})
        print(f"Prepared {len(manifest['rows'])} examples")
        return


def collect(args, parser, config):
    from .batching import InferenceConfig
    from .inference import capture, schedule
    from .models import CaptureConfig

    single = args.command == "capture"
    names = [args.model] if single else args.models
    splits = [args.split] if single else args.splits
    if len(set(names)) != len(names) or len(set(splits)) != len(splits):
        parser.error("Select each model and split only once")
    specs = config["models"]
    for name in names:
        if name not in specs or specs[name].get("deferred") or Path(name).name != name:
            parser.error(
                "Unknown model or unsupported architecture; see the model config"
            )
    if args.zero_mlp is not None and args.zero_mlp < 0:
        parser.error("MLP index must be non-negative")
    manifest = json.loads(args.manifest.read_text())
    if manifest["config"] != config["cohort"]:
        parser.error("Manifest and cohort configuration differ")
    settings = CaptureConfig(**config.get("capture", {}))
    inference = InferenceConfig(**config.get("inference", {}))
    storage = StorageConfig(**config.get("storage", {}))
    outputs = {}
    for split in splits:
        if not any(row["split"] == split for row in manifest["rows"]):
            parser.error(f"Empty split: {split}")
        for name in names:
            output = args.output if single else args.output / f"{name}-{split}.npz"
            if not args.resume and (
                output.exists() or Path(str(output) + ".tensors").exists()
            ):
                parser.error(f"{output}: use a fresh output or --resume")
            outputs[name, split] = output

    def run(name, adapter, retry):
        spec = specs[name]
        for split in splits:
            output = outputs[name, split]
            if retry and output.exists():
                continue
            with tracked_run("capture", enabled=not args.no_tracking) as tracker:
                if tracker:
                    tracker.params(config["cohort"])
                    tracker.params(
                        dict(
                            output=output,
                            model=name,
                            split=split,
                            manifest=args.manifest,
                            model_id=spec["model_id"],
                            model_revision=spec.get("revision"),
                            shard_directory=str(output) + ".tensors",
                        )
                    )
                    tracker.artifact("config.json", config)
                result = capture(
                    adapter,
                    manifest,
                    split,
                    spec,
                    args.zero_mlp,
                    output=output,
                    config=settings,
                    inference=inference,
                    storage=storage,
                    resume=args.resume or retry,
                )
                if tracker:
                    tracker.capture_summary(result)
                print(
                    name,
                    split,
                    "States:",
                    result["states"].shape,
                    "mean bits/byte:",
                    np.mean(result["bits_per_byte"]),
                    flush=True,
                )

    schedule(
        names,
        [args.device] if single else args.devices,
        "sequential" if single else args.execution,
        specs,
        run,
        inference,
        settings,
    )
