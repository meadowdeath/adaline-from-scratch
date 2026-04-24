"""Executable ADALINE example based on synthetic linearly-separable data."""

from __future__ import annotations

import numpy as np

from core.models import AdalineModel
from engine.trainer import Trainer
from optim.adaline_optimizer import AdalineConfig, AdalineOptimizer
from viz.visualizer import Visualizer


def main() -> None:
    """Train and evaluate ADALINE on a synthetic 2D classification task.

    Purpose:
        Demonstrate full workflow: data generation, training, predictions, and plots.

    Parameters:
        None.

    Return value:
        None.

    Raised exceptions:
        Propagates exceptions from model/trainer/visualizer if data is invalid.

    Side effects:
        Prints summary metrics and opens matplotlib windows.

    Notes:
        Labels follow ADALINE convention {-1, +1}.

    Example:
        python -m examples.main
    """
    rng = np.random.default_rng(1)
    x = rng.standard_normal(size=(100, 2))
    y = np.where(x[:, 0] + x[:, 1] > 0.0, 1, -1)

    model = AdalineModel(input_dim=2, seed=1)
    optimizer = AdalineOptimizer(AdalineConfig(lr=0.01))
    trainer = Trainer(model, optimizer)

    history = trainer.fit(x, y, epochs=20)
    preds = trainer.predict_class(x).reshape(-1)
    acc = float(np.mean(preds == y))

    print(f"Final training accuracy: {acc:.4f}")
    print("Final parameters:", model.parameters())

    Visualizer.plot_training_curves(history["sse_half"], history["accuracy"])
    Visualizer.plot_data_and_boundary(x, y, model.W, model.b)


if __name__ == "__main__":
    main()
