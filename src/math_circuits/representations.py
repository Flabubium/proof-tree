"""Transform captured activations into example-level representations."""

import numpy as np

from .storage import read_component

POOLINGS = ("boundary", "prompt_mean", "proof_mean", "all_mean")


def pooled_states(index, component, pooling):
    """Return one vector per example and block; never average incomplete spans."""
    if pooling not in POOLINGS:
        raise ValueError(f"Unknown pooling: {pooling}")
    if component == "residuals" and pooling == "boundary":
        return index["states"]
    vectors = []
    for i, example_id in enumerate(index["ids"]):
        sample = read_component(index, i, component)
        boundary, end = sample.boundary, len(sample.token_ids) - 1
        start, stop = {
            "boundary": (boundary, boundary + 1),
            "prompt_mean": (0, boundary + 1),
            "proof_mean": (boundary + 1, end),
            "all_mean": (0, end),
        }[pooling]
        left, right = np.searchsorted(sample.positions, [start, stop])
        if start >= stop or right - left != stop - start:
            raise ValueError(
                f"{pooling} requires a complete, non-empty span: {example_id}"
            )
        vectors.append(sample.values[:, left:right].mean(axis=1))
    return np.stack(vectors)
