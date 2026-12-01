"""Utilities for loading Mathlib statement/proof pairs."""

from __future__ import annotations

import random
from dataclasses import dataclass

from datasets import Dataset, load_dataset


@dataclass(slots=True)
class MathlibDataset:
    """Load and normalise Mathlib theorem statements and proofs.

    By default, data comes from ``phanerozoic/Lean4-Mathlib``, an ungated
    statement/proof export of Mathlib4. Domains are inferred from the first path
    component below ``Mathlib``. For example, ``Mathlib/Algebra/Group/Basic.lean``
    belongs to the ``Algebra`` domain.

    ``subsample`` may be either an absolute number of examples or a fraction in
    the interval ``(0, 1]``. A subsample contains every domain and has equal
    per-domain counts, differing by at most one when the requested size is not
    divisible by the number of domains.
    """

    dataset_name: str = "phanerozoic/Lean4-Mathlib"
    split: str = "train"
    statement_column: str = "statement"
    proof_column: str = "proof"
    location_column: str = "filename"
    subsample: int | float | None = None
    seed: int = 42
    revision: str | None = None

    def load(self) -> Dataset:
        """Download, normalise, and optionally subsample the dataset."""
        load_kwargs: dict[str, str] = {"split": self.split}
        if self.revision is not None:
            load_kwargs["revision"] = self.revision

        dataset = load_dataset(self.dataset_name, **load_kwargs)
        if not isinstance(dataset, Dataset):
            raise TypeError(
                f"Expected split {self.split!r} to produce a Dataset, "
                f"got {type(dataset).__name__}."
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

        sample_size = self._resolve_sample_size(len(dataset))
        if sample_size is not None and sample_size < len(dataset):
            dataset = self._uniform_subsample(dataset, sample_size)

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

        return dataset.select_columns(["statement", "proof", "domain"])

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

    def _resolve_sample_size(self, dataset_size: int) -> int | None:
        if self.subsample is None:
            return None

        if type(self.subsample) not in (int, float):
            raise TypeError("subsample must be an integer count or a float fraction")

        if isinstance(self.subsample, int):
            sample_size = self.subsample
            if sample_size <= 0:
                raise ValueError("integer subsample must be greater than zero")
        else:
            if not 0 < self.subsample <= 1:
                raise ValueError("float subsample must be in the interval (0, 1]")
            sample_size = max(1, round(dataset_size * self.subsample))

        if sample_size > dataset_size:
            raise ValueError(
                f"subsample ({sample_size}) exceeds dataset size ({dataset_size})"
            )
        return sample_size

    def _uniform_subsample(self, dataset: Dataset, sample_size: int) -> Dataset:
        indices_by_domain: dict[str, list[int]] = {}
        for index, domain in enumerate(dataset["domain"]):
            indices_by_domain.setdefault(domain, []).append(index)

        domains = sorted(indices_by_domain)
        domain_count = len(domains)
        if sample_size < domain_count:
            raise ValueError(
                f"subsample ({sample_size}) must be at least the number of "
                f"domains ({domain_count}) to represent every domain"
            )

        per_domain, remainder = divmod(sample_size, domain_count)
        undersized = [
            domain
            for domain, indices in indices_by_domain.items()
            if len(indices) < per_domain
        ]
        if undersized:
            raise ValueError(
                "cannot create a uniform subsample because these domains have "
                f"fewer than {per_domain} examples: {', '.join(sorted(undersized))}"
            )

        rng = random.Random(self.seed)
        extra_candidates = [
            domain
            for domain in domains
            if len(indices_by_domain[domain]) > per_domain
        ]
        if len(extra_candidates) < remainder:
            raise ValueError(
                "cannot distribute the subsample remainder while keeping domain "
                "counts within one example"
            )
        extra_domains = set(rng.sample(extra_candidates, remainder))

        selected_indices: list[int] = []
        for domain in domains:
            domain_indices = indices_by_domain[domain]
            count = per_domain + (domain in extra_domains)
            selected_indices.extend(rng.sample(domain_indices, count))

        rng.shuffle(selected_indices)
        return dataset.select(selected_indices)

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
