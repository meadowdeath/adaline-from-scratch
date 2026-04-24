"""Batch gradient-descent optimizer for ADALINE."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class AdalineConfig:
    """Configuration for ADALINE optimization.

    Purpose and responsibility:
        Store optimizer hyperparameters for reproducible training.

    Constructor parameters:
        lr (float): Learning rate. Must be > 0.

    Behavior/state:
        Stateless configuration object.

    Usage example:
        >>> cfg = AdalineConfig(lr=0.01)
    """

    lr: float = 0.01


class AdalineOptimizer:
    """Apply one batch gradient-descent update for ADALINE.

    Purpose and responsibility:
        Update model parameters using gradients from linear outputs and SSE/MSE objective.

    Main attributes:
        cfg (AdalineConfig): Optimization hyperparameters.

    Key methods:
        - ``step``: In-place parameter update using full-batch errors.
    """

    def __init__(self, config: AdalineConfig) -> None:
        """Initialize optimizer.

        Purpose:
            Validate and store configuration for update steps.

        Parameters:
            config (AdalineConfig): Learning configuration.

        Return value:
            None.

        Raised exceptions:
            ValueError: If ``lr <= 0``.

        Side effects:
            Stores configuration reference.
        """
        if config.lr <= 0:
            raise ValueError("lr must be > 0")
        self.cfg = config

    def step(
        self,
        params: Dict[str, np.ndarray],
        x: np.ndarray,
        errors: np.ndarray,
    ) -> None:
        """Apply one batch ADALINE update.

        Purpose:
            Update ``W`` and ``b`` using full-dataset errors.

        Parameters:
            params (Dict[str, np.ndarray]): Mutable parameter dict with keys ``W`` and ``b``.
            x (np.ndarray): Input matrix shape ``(n_samples, input_dim)``.
            errors (np.ndarray): Residual vector ``(y_true - y_pred)`` with shape ``(n_samples,)``.

        Return value:
            None.

        Raised exceptions:
            KeyError: If ``W`` or ``b`` is missing.
            ValueError: If shapes are incompatible.

        Side effects:
            Mutates parameter arrays in place.

        Notes:
            Update equations:
                ``W <- W + lr * X^T @ errors``
                ``b <- b + lr * sum(errors)``
        """
        if "W" not in params or "b" not in params:
            raise KeyError("params must contain 'W' and 'b'")

        W = params["W"]
        b = params["b"]

        if x.ndim != 2:
            raise ValueError("x must be a 2D array")
        if errors.ndim != 1:
            raise ValueError("errors must be a 1D array")
        if x.shape[0] != errors.shape[0]:
            raise ValueError(
                f"x and errors size mismatch: {x.shape[0]} vs {errors.shape[0]}"
            )
        if x.shape[1] != W.shape[0]:
            raise ValueError(
                f"feature mismatch: x has {x.shape[1]}, W has {W.shape[0]}"
            )

        # Batch gradient step for linear unit under squared error objective.
        W += self.cfg.lr * x.T.dot(errors)
        b += self.cfg.lr * errors.sum()
