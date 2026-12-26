"""Old names of `knode.residual`, the single implementation."""

from knode.residual import HORIZONS, features, predict, residual_function
from knode.residual import rollout_error as twist_errors

evaluate = predict

__all__ = ["HORIZONS", "evaluate", "features", "residual_function", "twist_errors"]
