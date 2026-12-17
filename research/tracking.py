"""
Experiment tracking with MLflow, stored locally in this repository (mlflow.db and mlruns/).

Three levels
    experiment   a line of work, e.g. mnist-fovea, with a description
    study        one comparison inside it: a parent run with notes and the plots or GIFs comparing its runs
    run          one training: notes, parameters, metrics over time, output files, and the code that ran

    study = tracking.study("mnist-fovea", "Reading digits with a moving fovea.", "movers", "Which mover ...?")
    with tracking.run(study, "gru seed 0", "Why this run exists.", {"lr": 1e-3}, files=[__file__]):
        mlflow.log_metric("val_accuracy", 0.9, step=1)
    tracking.attach(study, "results/movers.png")

Browse
    MLFLOW_DISABLE_TELEMETRY=true .venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
"""

import fcntl
import os
import sys
from contextlib import contextmanager
from pathlib import Path

os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"       # must be set before the import

import mlflow
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parents[1]
NOTE = "mlflow.note.content"                          # what the UI shows as "Description"


def _client():
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    return MlflowClient()


def study(experiment, about, name, note):
    """Run id of a study's parent run, creating it and its experiment if needed. Notes are refreshed."""
    with open(ROOT / "mlflow.db.lock", "w") as lock:       # runs started together must not each create it
        fcntl.flock(lock, fcntl.LOCK_EX)
        client = _client()
        found = client.get_experiment_by_name(experiment)
        exp = found.experiment_id if found else client.create_experiment(experiment, artifact_location=(ROOT / "mlruns" / experiment).as_uri())
        client.set_experiment_tag(exp, NOTE, about)
        runs = client.search_runs([exp], f"tags.level = 'study' and tags.study = '{name}'")
        if runs:
            run_id = runs[0].info.run_id
        else:
            run_id = client.create_run(exp, run_name=f"STUDY {name}", tags={"level": "study", "study": name}).info.run_id
            client.set_terminated(run_id)
        client.set_tag(run_id, NOTE, note)
    return run_id


@contextmanager
def run(study_id, name, note, params, files=()):
    """One tracked training. `files` are copied into the run; pass the scripts, as code is often uncommitted."""
    parent = _client().get_run(study_id)
    tags = {"level": "run", "study": parent.data.tags["study"], "command": " ".join(sys.argv)}
    with mlflow.start_run(experiment_id=parent.info.experiment_id, run_name=name, parent_run_id=study_id, tags=tags, description=note) as active:
        mlflow.log_params(params)
        for f in files:
            mlflow.log_artifact(str(f), "code")
        yield active


def curve(name, values):
    """Log a whole curve to the active run, e.g. accuracy after 1, 2, ... patches (steps count from 1)."""
    for step, v in enumerate(values, 1):
        mlflow.log_metric(name, float(v), step=step)


def attach(run_id, *paths, folder=None):
    """Add plots, GIFs or other files to a study or run, finished or not."""
    for p in paths:
        _client().log_artifact(run_id, str(p), folder)
