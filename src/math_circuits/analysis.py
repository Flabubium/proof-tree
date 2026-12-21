"""Layerwise domain probes and cross-family representation comparisons."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .representations import pooled_states
from .storage import read_component


def layer_cka(left, right):
    """Linear CKA for every block pair, using aligned [example, block, width] arrays."""
    if left.ndim != 3 or right.ndim != 3 or len(left) != len(right) or len(left) < 3:
        raise ValueError(
            "Need at least three paired examples with block and width axes"
        )

    def gram_vectors(array):
        vectors = []
        for layer in array.transpose(1, 0, 2):
            x = layer.astype(np.float64)
            x -= x.mean(axis=0)
            gram = x @ x.T
            norm = np.linalg.norm(gram)
            if not np.isfinite(norm) or norm == 0:
                raise ValueError("CKA undefined for constant or nonfinite activations")
            vectors.append(gram.ravel() / norm)
        return np.stack(vectors)

    return gram_vectors(left) @ gram_vectors(right).T


def domain_probe(train, dev):
    """Fixed regularisation, one linear probe per block, no test access."""
    if train["split"].item() != "train" or dev["split"].item() != "dev":
        raise ValueError("Expected train and dev captures")
    if (
        train["model"].item() != dev["model"].item()
        or train["zero_mlp"].item() != dev["zero_mlp"].item()
        or train["cohort"].item() != dev["cohort"].item()
    ):
        raise ValueError("Mismatched model, intervention or cohort")
    if set(train["files"]) & set(dev["files"]):
        raise ValueError("Shared source files")
    scores = []
    for x, y in zip(
        train["states"].swapaxes(0, 1), dev["states"].swapaxes(0, 1), strict=True
    ):
        probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
        pred = probe.fit(x, train["domains"]).predict(y)
        scores.append(float(f1_score(dev["domains"], pred, average="macro")))
    return scores


def require_aligned(a, b):
    for key in ("cohort", "ids", "split"):
        if not np.array_equal(a[key], b[key]):
            raise ValueError(f"Cannot compare unaligned captures: {key}")


def compare(a, b, *, component="residuals", pooling="boundary"):
    """Compare example-level representations without assuming shared tokenisation."""
    require_aligned(a, b)
    return layer_cka(
        pooled_states(a, component, pooling), pooled_states(b, component, pooling)
    )


def _require_intervention(clean, changed):
    require_aligned(clean, changed)
    if (
        clean["model"] != changed["model"]
        or clean["zero_mlp"] != -1
        or changed["zero_mlp"] < 0
    ):
        raise ValueError("Expected baseline then intervention from the same model")
    for key in ("domains", "files"):
        if not np.array_equal(clean.get(key), changed.get(key)):
            raise ValueError(f"Mismatched intervention {key}")


# Cluster Bootstrapping
# Avoids additional ablated inferences
def _file_interval(values, files):
    """Percentile bootstrap of the row mean, resampling entire source files."""
    _, groups = np.unique(files, return_inverse=True)
    counts = np.bincount(groups)
    # Cluster counts
    if len(counts) < 10:
        return None
    sums = np.bincount(groups, weights=values)
    draws = np.random.default_rng(42).integers(len(counts), size=(2000, len(counts)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def effects(clean, changed, *, detailed=False):
    """Paired BPB changes; positive means worse reference-proof prediction."""
    _require_intervention(clean, changed)
    delta = np.asarray(changed["bits_per_byte"]) - np.asarray(clean["bits_per_byte"])
    domains = np.asarray(clean["domains"])
    result = {}
    for domain in np.unique(domains):
        mask = domains == domain
        values = delta[mask]
        mean = float(values.mean())
        if not detailed:
            result[str(domain)] = mean
            continue
        files = np.asarray(clean["files"])[mask]
        result[str(domain)] = dict(
            n=len(values),
            mean=mean,
            median=float(np.median(values)),
            std=float(values.std(ddof=1)) if len(values) > 1 else None,
            fraction_positive=float((values > 0).mean()),
            n_files=len(np.unique(files)),
            ci95=_file_interval(values, files),
            ids=np.asarray(clean["ids"])[mask].tolist(),
            deltas=values.tolist(),
        )
    return result


def activation_effects(clean, changed, *, component="residuals"):
    """Yield paired [block, position] metrics for one example at a time."""
    _require_intervention(clean, changed)
    for i, example_id in enumerate(clean["ids"]):
        a = read_component(clean, i, component)
        b = read_component(changed, i, component)
        if (
            a.boundary != b.boundary
            or a.values.shape != b.values.shape
            or not np.array_equal(a.token_ids, b.token_ids)
            or not np.array_equal(a.positions, b.positions)
        ):
            raise ValueError(
                f"Unaligned tokens, positions or activation shapes: {example_id}"
            )
        distance = np.linalg.norm(b.values - a.values, axis=-1)
        base = np.linalg.norm(a.values, axis=-1)
        denom = base * np.linalg.norm(b.values, axis=-1)
        dot = np.einsum("ltf,ltf->lt", a.values, b.values)
        cosine = np.divide(dot, denom, out=np.full_like(dot, np.nan), where=denom > 0)
        yield dict(
            id=str(example_id),
            domain=str(clean["domains"][i]),
            component=component,
            positions=a.positions,
            boundary=a.boundary,
            token_ids=a.token_ids[a.positions],
            absolute=distance,
            relative=distance / (base + 1e-8),
            cosine=cosine.clip(-1, 1),
        )
