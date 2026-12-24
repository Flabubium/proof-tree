"""Encode separate prompt and target spans and budget right-padded batches."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class InferenceConfig:
    max_batch_size: int = 16
    max_batch_tokens: int = 2048
    max_sequence_tokens: int = 2048
    length_bucketing: bool = True
    attention_backend: str | None = None

    def __post_init__(self):
        for limit in (
            self.max_batch_size,
            self.max_batch_tokens,
            self.max_sequence_tokens,
        ):
            if type(limit) is not int or limit < 1:
                raise ValueError(
                    "Batch size and token limits must be positive integers"
                )


@dataclass(frozen=True)
class EncodedExample:
    index: int
    token_ids: torch.Tensor
    offsets: torch.Tensor
    boundary: int
    target_bytes: int

    @property
    def length(self) -> int:
        """Number of forwarded tokens, excluding the final label."""
        return len(self.token_ids) - 1


def encode(
    tokeniser, index: int, prompt: str, target: str, max_tokens: int
) -> EncodedExample:
    options = dict(add_special_tokens=False, return_offsets_mapping=True)
    source = tokeniser(prompt, **options)
    proof = tokeniser(target, **options)
    prefix, labels = source["input_ids"], proof["input_ids"]
    if not prefix or not labels or len(prefix) + len(labels) > max_tokens:
        raise ValueError(
            "Empty prompt/target or token limit exceeded; never truncate silently"
        )
    return EncodedExample(
        index=index,
        token_ids=torch.tensor(prefix + labels, dtype=torch.long),
        offsets=torch.cat(
            (
                torch.tensor(source["offset_mapping"]),
                torch.tensor(proof["offset_mapping"]) + len(prompt),
            )
        ),
        boundary=len(prefix) - 1,
        target_bytes=len(target.encode()),
    )


def batches(
    examples: Iterable[EncodedExample], config: InferenceConfig
) -> Iterator[list[EncodedExample]]:
    """Greedily pack examples, charging every row for the longest forward."""
    if config.length_bucketing:
        examples = sorted(examples, key=lambda example: example.length)
    batch = []
    width = 0
    for example in examples:
        if len(example.token_ids) > config.max_sequence_tokens:
            raise ValueError(f"Example {example.index} exceeds max_sequence_tokens")
        if example.length > config.max_batch_tokens:
            raise ValueError(f"Example {example.index} exceeds max_batch_tokens")
        padded = max(width, example.length) * (len(batch) + 1)
        if len(batch) == config.max_batch_size or padded > config.max_batch_tokens:
            yield batch
            batch = []
            width = 0
        batch.append(example)
        width = max(width, example.length)
    if batch:
        yield batch
