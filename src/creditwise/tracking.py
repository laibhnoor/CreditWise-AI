"""MLflow helpers: one tracking database and one artifact store for the project."""
from __future__ import annotations

import platform

import mlflow

from . import config


def setup_mlflow(experiment: str = config.MLFLOW_EXPERIMENT) -> str:
    """Point MLflow at the project's SQLite store and return the experiment id.

    A SQLite backend (rather than the plain ./mlruns folder) is used because the
    Model Registry needs a database backend.
    """
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    exp = mlflow.get_experiment_by_name(experiment)
    exp_id = exp.experiment_id if exp else mlflow.create_experiment(
        experiment, artifact_location=config.MLFLOW_ARTIFACT_ROOT
    )
    mlflow.set_experiment(experiment)
    return exp_id


def environment_info() -> dict:
    import numpy, pandas, shap, sklearn, xgboost
    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "scikit-learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "shap": shap.__version__,
        "mlflow": mlflow.__version__,
    }
