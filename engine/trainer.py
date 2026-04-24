"""ADALINE training engine."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from core.models import AdalineModel
from optim.adaline_optimizer import AdalineOptimizer


class Trainer:
    """Coordinate ADALINE training and inference.

    Purpose and responsibility:
        Run epoch-based batch training, track cost, and expose prediction helpers.

    Main attributes:
        model (AdalineModel): Linear neuron model.
        optimizer (AdalineOptimizer): Batch update mechanism.
        history (Dict[str, List[float]]): Stores per-epoch metrics (`sse_half`, `accuracy`).

    Behavior/state:
        - Uses full-batch updates each epoch.
        - History accumulates across multiple ``fit`` calls unless cleared.

    Usage example:
        >>> trainer = Trainer(model, optimizer)
        >>> history = trainer.fit(X, y, epochs=20)
    """

    def __init__(self, model: AdalineModel, optimizer: AdalineOptimizer) -> None:
        """Bind model and optimizer for ADALINE training.

        Parameters:
            model (AdalineModel): Trainable model.
            optimizer (AdalineOptimizer): Optimizer instance.
        """
        self.model = model
        self.optimizer = optimizer
        self.history: Dict[str, List[float]] = {"sse_half": [], "accuracy": []}

    def fit(self, x: np.ndarray, y: np.ndarray, epochs: int = 20) -> Dict[str, List[float]]:
        """Train ADALINE for a fixed number of epochs.

        Purpose:
            Minimize squared error objective using batch updates.

        Parameters:
            x (np.ndarray): Input matrix shape ``(n_samples, input_dim)``.
            y (np.ndarray): Labels shape ``(n_samples,)`` or ``(n_samples,1)`` in {-1, +1}.
            epochs (int): Number of training epochs. Must be >= 1.

        Return value:
            Dict[str, List[float]]: History dictionary with keys `sse_half`, `accuracy`.

        Raised exceptions:
            ValueError: If epochs invalid, shapes mismatch, or labels are not in {-1, +1}.

        Side effects:
            - Mutates model parameters.
            - Appends metrics to ``history``.

        Notes:
            Cost tracked is ``0.5 * sum(errors^2)`` to match classic ADALINE notation.
        """
        if epochs < 1:
            raise ValueError("epochs must be >= 1")

        x2 = np.asarray(x, dtype=float)
        y2 = np.asarray(y).reshape(-1)

        if x2.ndim != 2:
            raise ValueError("x must be a 2D array")
        if x2.shape[0] != y2.shape[0]:
            raise ValueError(
                f"x and y must have same number of samples; got {x2.shape[0]} and {y2.shape[0]}"
            )
        if not np.all(np.isin(y2, [-1, 1])):
            raise ValueError("y must contain only labels {-1, +1}")

        params = self.model.parameters()

        for _ in range(epochs):
            raw_output_before = self.model.predict_raw(x2).reshape(-1)
            errors_before = y2 - raw_output_before

            self.optimizer.step(params, x2, errors_before)

            # Recompute predictions after the update so all reported metrics
            # correspond to the same (post-update) parameter state.
            raw_output_after = self.model.predict_raw(x2).reshape(-1)
            errors_after = y2 - raw_output_after
            cost = 0.5 * float(np.sum(errors_after ** 2))

            y_hat = self.model.predict_class(x2).reshape(-1)
            accuracy = float(np.mean(y_hat == y2))

            self.history["sse_half"].append(cost)
            self.history["accuracy"].append(accuracy)

        return self.history

    def predict_raw(self, x: np.ndarray) -> np.ndarray:
        """Predict continuous output values.

        Parameters:
            x (np.ndarray): Input matrix.

        Return value:
            np.ndarray: Continuous outputs shape ``(n_samples, 1)``.
        """
        return self.model.predict_raw(x)

    def predict_class(self, x: np.ndarray) -> np.ndarray:
        """Predict binary class labels in {-1, +1}.

        Parameters:
            x (np.ndarray): Input matrix.

        Return value:
            np.ndarray: Class outputs shape ``(n_samples, 1)``.
        """
        return self.model.predict_class(x)
