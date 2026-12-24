"""Optional MLflow tracking for data collection and research experiments."""

import os
from contextlib import contextmanager
from pathlib import Path
from threading import Lock

import numpy as np


_initialisation = Lock()


def _start(run_name):
    from mlflow import MlflowClient

    uri = os.getenv("MLFLOW_TRACKING_URI")
    if not uri:
        Path("runs").mkdir(exist_ok=True)
        uri = "sqlite:///runs/mlflow.db"
    client = MlflowClient(tracking_uri=uri)
    name = os.getenv("MLFLOW_EXPERIMENT_NAME") or "proof-tree"
    experiment = client.get_experiment_by_name(name)
    experiment_id = (
        experiment.experiment_id if experiment else client.create_experiment(name)
    )
    run = client.create_run(experiment_id, run_name=run_name)
    return client, run.info.run_id


@contextmanager
def tracked_run(run_name: str, *, enabled: bool = True):
    """Yield a tracker for a named run, or None without contacting MLflow."""
    if not enabled:
        yield None
        return

    # Concurrent workers may share a new SQLite database and experiment.
    with _initialisation:
        client, run_id = _start(run_name)
    try:
        yield Tracker(client, run_id)
    except BaseException:
        client.set_terminated(run_id, status="FAILED")
        raise
    else:
        client.set_terminated(run_id)


class Tracker:
    def __init__(self, client, run_id):
        self.client = client
        self.run_id = run_id

    def params(self, values):
        for key, value in values.items():
            self.client.log_param(self.run_id, key, str(value))

    def metrics(self, values, *, step=0):
        for key, value in values.items():
            self.client.log_metric(self.run_id, key, float(value), step=step)

    def artifact(self, name, data):
        self.client.log_dict(self.run_id, data, name)

    def capture_summary(self, result):
        self.params(
            {
                "cohort_hash": result["cohort"],
                "capture_config": result["capture_config"],
            }
        )
        scores = np.asarray(result["bits_per_byte"])
        domains = np.asarray(result["domains"])
        self.metrics(
            {
                "examples": len(scores),
                "mean_nll": np.mean(result["nll"]),
                "mean_bits_per_byte": scores.mean(),
            }
        )
        for domain in np.unique(domains):
            self.metrics({f"bits_per_byte/{domain}": scores[domains == domain].mean()})
