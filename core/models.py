"""Model definitions for ADALINE experiments."""

from __future__ import annotations

from typing import Dict

import numpy as np


class AdalineModel:
    """Adaptive Linear Neuron model with linear activation.

    Purpose and responsibility:
        Store trainable parameters and produce continuous linear outputs.

    Main attributes:
        W (np.ndarray): Weight vector with shape ``(input_dim,)``.
        b (np.ndarray): Bias scalar stored as shape ``(1,)``.

    Constructor parameters:
        input_dim (int): Number of input features. Must be >= 1.
        seed (int): RNG seed for reproducible initialization.

    Behavior/state:
        - Parameters are mutable and updated by an external optimizer.
        - ``activation`` is identity for classic ADALINE.

    Key methods:
        - ``net_input``: Compute ``X @ W + b``.
        - ``activation``: Identity mapping.
        - ``predict_raw``: Continuous output.
        - ``predict_class``: Thresholded class in {-1, +1}.
        - ``parameters``: Return parameter references.

    Usage example:
        >>> model = AdalineModel(input_dim=2, seed=1)
        >>> y_raw = model.predict_raw(np.array([[0.2, -1.1]]))
        >>> y_cls = model.predict_class(np.array([[0.2, -1.1]]))
    """

    def __init__(self, input_dim: int, seed: int = 1) -> None:
        """Initialize ADALINE parameters.

        Purpose:
            Create a linear model with small random weights and zero bias.

        Parameters:
            input_dim (int): Feature count. Must be positive.
            seed (int): Random seed used by NumPy generator.

        Return value:
            None.

        Raised exceptions:
            ValueError: If ``input_dim < 1``.

        Side effects:
            Allocates mutable arrays for weights and bias.
        """
        if input_dim < 1:
            raise ValueError("input_dim must be >= 1")

        rng = np.random.default_rng(seed)
        self.W = rng.normal(0.0, 0.1, size=(input_dim,))
        self.b = np.zeros((1,), dtype=float)

    def net_input(self, x: np.ndarray) -> np.ndarray:
        """Compute linear net input.

        Purpose:
            Return the affine score ``X @ W + b`` for each sample.

        Parameters:
            x (np.ndarray): Input matrix with shape ``(n_samples, input_dim)``.

        Return value:
            np.ndarray: Linear scores with shape ``(n_samples,)``.

        Raised exceptions:
            ValueError: If dimensions are incompatible for matrix multiplication.

        Side effects:
            None.
        """
        x2 = np.atleast_2d(x)
        return x2 @ self.W + self.b[0]

    def activation(self, z: np.ndarray) -> np.ndarray:
        """Identity activation for ADALINE.

        Purpose:
            Keep output linear (no non-linear squashing in training path).

        Parameters:
            z (np.ndarray): Net input values.

        Return value:
            np.ndarray: Same values as input ``z``.

        Side effects:
            None.
        """
        return z

    def predict_raw(self, x: np.ndarray) -> np.ndarray:
        """Predict continuous output.

        Purpose:
            Provide regression-like output used to compute training error.

        Parameters:
            x (np.ndarray): Input matrix with shape ``(n_samples, input_dim)``.

        Return value:
            np.ndarray: Continuous output values with shape ``(n_samples, 1)``.

        Side effects:
            None.
        """
        y = self.activation(self.net_input(x))
        return y.reshape(-1, 1)

    def predict_class(self, x: np.ndarray) -> np.ndarray:
        """Predict binary class labels in {-1, +1}.

        Purpose:
            Convert continuous ADALINE output into decision labels via threshold at 0.

        Parameters:
            x (np.ndarray): Input matrix with shape ``(n_samples, input_dim)``.

        Return value:
            np.ndarray: Predicted labels with shape ``(n_samples, 1)``.

        Side effects:
            None.

        Notes:
            Label encoding is {-1, +1}. If your dataset uses {0,1}, remap first.
        """
        raw = self.net_input(x)
        labels = np.where(raw >= 0.0, 1, -1)
        return labels.reshape(-1, 1)

    def parameters(self) -> Dict[str, np.ndarray]:
        """Return trainable parameter references.

        Purpose:
            Expose mutable arrays for optimizer updates.

        Return value:
            Dict[str, np.ndarray]: ``{"W": self.W, "b": self.b}``.

        Side effects:
            None directly; returned arrays are live references.
        """
        return {"W": self.W, "b": self.b}
