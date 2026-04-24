"""Matplotlib visualization utilities for ADALINE learning diagnostics."""

from __future__ import annotations

from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np


class Visualizer:
    """Centralized plotting helpers for ADALINE training.

    Purpose and responsibility:
        Keep plotting logic out of model/trainer code and provide consistent figures.

    Caller must know:
        Methods call ``plt.show()`` and may block execution in interactive environments.
    """

    @staticmethod
    def plot_training_curves(sse_half: Sequence[float], accuracy: Sequence[float]) -> None:
        """Plot ADALINE cost and accuracy per epoch.

        Purpose:
            Visualize convergence and classification quality over training epochs.

        Parameters:
            sse_half (Sequence[float]): Half-SSE cost per epoch.
            accuracy (Sequence[float]): Accuracy per epoch in [0, 1].

        Raised exceptions:
            ValueError: If sequence lengths differ.

        Side effects:
            Displays a matplotlib figure with two subplots.
        """
        if len(sse_half) != len(accuracy):
            raise ValueError(
                f"sse_half and accuracy length mismatch: {len(sse_half)} vs {len(accuracy)}"
            )

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        axes[0].set_title("ADALINE - Cost (0.5*SSE)")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Cost")
        axes[0].plot(sse_half, marker="o")
        axes[0].grid(True)

        axes[1].set_title("ADALINE - Accuracy")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].plot(accuracy)
        axes[1].set_ylim(0.0, 1.05)
        axes[1].grid(True)

        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_data_and_boundary(
        x: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray,
        bias: float | np.ndarray,
    ) -> None:
        """Plot 2D dataset and learned ADALINE linear decision boundary.

        Purpose:
            Show class distribution and classifier separating line in feature space.

        Parameters:
            x (np.ndarray): Samples with shape ``(n_samples, 2)``.
            y (np.ndarray): Labels in {-1, +1} with shape ``(n_samples,)`` or ``(n_samples,1)``.
            weights (np.ndarray): Learned weights with shape ``(2,)``.
            bias (float | np.ndarray): Learned bias scalar.

        Raised exceptions:
            ValueError: If inputs have invalid shapes.

        Side effects:
            Displays a matplotlib figure.
        """
        if x.ndim != 2 or x.shape[1] != 2:
            raise ValueError(f"x must have shape (n_samples, 2); got {x.shape}")

        y2 = np.asarray(y).reshape(-1)
        if x.shape[0] != y2.shape[0]:
            raise ValueError(
                f"x and y must have same number of samples; got {x.shape[0]} and {y2.shape[0]}"
            )

        w = np.asarray(weights, dtype=float).reshape(-1)
        if w.shape[0] != 2:
            raise ValueError(f"weights must have shape (2,); got {w.shape}")

        b = float(np.asarray(bias).reshape(-1)[0])

        plt.figure(figsize=(6, 5))
        plt.scatter(x[y2 == 1, 0], x[y2 == 1, 1], label="Class +1", marker="x", s=90)
        plt.scatter(x[y2 == -1, 0], x[y2 == -1, 1], label="Class -1", marker="o", s=70)

        x1 = np.linspace(x[:, 0].min() - 0.2, x[:, 0].max() + 0.2, 200)

        # Boundary equation from w1*x1 + w2*x2 + b = 0.
        if np.isclose(w[1], 0.0):
            if np.isclose(w[0], 0.0):
                raise ValueError("invalid boundary: both weights are near zero")
            x_vertical = -b / w[0]
            plt.axvline(x_vertical, linestyle="--", linewidth=2, label="Decision Boundary")
        else:
            x2_line = -(b + w[0] * x1) / w[1]
            plt.plot(x1, x2_line, linestyle="--", linewidth=2, label="Decision Boundary")

        plt.xlabel("x1")
        plt.ylabel("x2")
        plt.title("ADALINE - Data and Learned Boundary")
        plt.grid(True)
        plt.legend()
        plt.show()
