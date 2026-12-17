"""Utilities for loading Mathlib statement/proof pairs."""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from dataclasses import dataclass

from datasets import Dataset, load_dataset


@dataclass(slots=True)
class MathlibDataset:
    """Load and normalise Mathlib theorem statements and proofs.

    By default, data comes from ``phanerozoic/Lean4-Mathlib``, an ungated
    statement/proof export of Mathlib4. Domains are inferred from the first path
    component below ``Mathlib``. For example, ``Mathlib/Algebra/Group/Basic.lean``
    belongs to the ``Algebra`` domain.

    All rows and source metadata are retained. Use ``cohort`` to sample
    and partition examples by domain and source file.
    """

    dataset_name: str = "phanerozoic/Lean4-Mathlib"
    split: str = "train"
    statement_column: str = "statement"
    proof_column: str = "proof"
    location_column: str = "filename"
    revision: str | None = None

    def load(self) -> Dataset:
        """Download and normalise the full requested split."""
        dataset = load_dataset(
            self.dataset_name,
            split=self.split,
            revision=self.revision,
        )
        return self.prepare(dataset)

    def prepare(self, dataset: Dataset) -> Dataset:
        """Normalise an already loaded dataset, useful for local data and tests."""
        self._validate_columns(dataset)

        dataset = dataset.map(
            lambda location: {"domain": self._domain_from_location(location)},
            input_columns=self.location_column,
            desc="Inferring Mathlib domains",
        )

        rename_map = {
            source: target
            for source, target in (
                (self.statement_column, "statement"),
                (self.proof_column, "proof"),
            )
            if source != target
        }
        if rename_map:
            dataset = dataset.rename_columns(rename_map)

        return dataset

    def _validate_columns(self, dataset: Dataset) -> None:
        required = {
            self.statement_column,
            self.proof_column,
            self.location_column,
        }
        missing = required.difference(dataset.column_names)
        if missing:
            raise ValueError(
                "Mathlib dataset is missing required columns: "
                + ", ".join(sorted(missing))
            )

    @staticmethod
    def _domain_from_location(location: object) -> str:
        if not isinstance(location, str) or not location.strip():
            return "Unknown"

        normalised = location.strip().replace("\\", "/")
        if normalised.casefold().endswith(".lean"):
            normalised = normalised[:-5]
        components = [
            component
            for component in normalised.replace("/", ".").split(".")
            if component
        ]
        if not components:
            return "Unknown"
        if components[0].casefold() == "mathlib":
            return components[1] if len(components) > 1 else "Mathlib"
        return components[0]


def cohort(
    dataset: Dataset, domains: list[str], per_domain: int, seed: int
) -> list[dict]:
    """Sample equal counts after partitioning source files, never individual rows."""
    if len(set(domains)) != len(domains) or len(domains) < 2 or per_domain < 10:
        raise ValueError(
            "Specify distinct domains (at least two) and at least 10 rows each"
        )
    files = {d: defaultdict(list) for d in domains}
    seen = set()
    for row in dataset:
        domain = row["domain"]
        if domain not in files or row["type"] not in ("theorem", "lemma"):
            continue
        # The export includes the declaration name, then binders and/or a colon.
        # Eliminates lexical heuristics.
        parts = row["statement"].split(maxsplit=1)
        if (
            len(parts) != 2
            or not parts[1].startswith(("(", "{", "[", "⦃", ":"))
            or not row["proof"].strip()
        ):
            continue

        # Deduplication based on whitespaces.
        # Mathematically equivalent statements would still pass.
        body = parts[1].strip()
        key = " ".join(body.split())
        if key in seen:
            continue
        seen.add(key)
        identity = (row["commit"], row["filename"], row["symbolic_name"], body)
        row["id"] = hashlib.sha256("\0".join(identity).encode()).hexdigest()
        row["prompt"] = f"example {body} :="
        files[domain][row["filename"]].append(row)

    # File-based splitting
    # Intuition: examples in same files might be intertwined.
    rng = random.Random(seed)
    result = []
    holdout = max(1, round(per_domain * 0.15))
    for domain, groups in files.items():
        paths = sorted(groups)
        rng.shuffle(paths)
        cut = max(1, round(len(paths) * 0.15))
        for split, subset, count in [
            ("dev", paths[:cut], holdout),
            ("test", paths[cut : 2 * cut], holdout),
            ("train", paths[2 * cut :], per_domain - 2 * holdout),
        ]:
            pool = [r for path in subset for r in groups[path]]
            if len(pool) < count:
                raise ValueError(
                    f"{domain}/{split}: need {count} rows, found {len(pool)}"
                )
            result.extend(dict(r, split=split) for r in rng.sample(pool, count))
    return result
