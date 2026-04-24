# ADALINE Package

Minimal educational NumPy implementation of ADALINE (Adaptive Linear Neuron) designed to expose the learning dynamics of a linear model for binary classification.

## Quick Start

```bash
python -m pip install -r requirements.txt
python -m examples.main
```

## Description

This project demonstrates the complete ADALINE workflow:

- model initialization
- batch training with squared-error objective
- threshold-based classification from continuous outputs
- visualization of convergence and linear decision boundary

The code is intentionally modular so model, optimizer, trainer, and plotting logic remain easy to inspect.

## Motivation

This repository is educational. It uses NumPy instead of high-level ML frameworks so each training step is transparent.
Unlike Perceptron updates based on misclassification, ADALINE optimizes squared error using continuous outputs.

ADALINE is useful for understanding:

- linear neuron behavior (`z = w^T x + b`)
- squared-error minimization with batch updates
- the difference between continuous training output and thresholded class output

## ADALINE Overview

For input matrix `X`, ADALINE computes:

```text
y_hat = XW + b   (continuous output)
```

Training uses residuals and batch updates:

```text
errors = y - y_hat
W <- W + lr * X^T * errors
b <- b + lr * sum(errors)
```

In this implementation, labels are encoded in `{-1, +1}`.
Final class labels are obtained by thresholding the continuous output at zero.

## Project Structure

```text
.
|-- docs/
|   `-- math_breakdown.md         # Full mathematical explanation
|-- core/
|   |-- __init__.py
|   `-- models.py                 # AdalineModel
|-- engine/
|   |-- __init__.py
|   `-- trainer.py                # Training loop and metrics
|-- examples/
|   `-- main.py                   # End-to-end demo
|-- optim/
|   |-- __init__.py
|   `-- adaline_optimizer.py      # Batch update rule and config
|-- viz/
|   |-- __init__.py
|   `-- visualizer.py             # Curves and decision boundary plots
|-- requirements.txt
|-- .gitignore
|-- .gitattributes
`-- LICENSE
```

## Installation

Install dependencies from the project root:

```bash
python -m pip install -r requirements.txt
```

If you use Conda, activate your environment first and then run the same command:

```bash
conda activate ia_env
python -m pip install -r requirements.txt
```

## Usage

Run the example from the project root:

```bash
python -m examples.main
```

If you prefer an explicit interpreter, use the Python executable from your active environment:

```bash
<path-to-python> -m examples.main
```

The `examples/` module contains runnable demos and is intended to be executed with `-m`.

The example in [`examples/main.py`](examples/main.py) generates synthetic 2D data and labels using:

```python
y = np.where(x[:, 0] + x[:, 1] > 0.0, 1, -1)
```

It then:

- initializes an `AdalineModel`
- trains it with `Trainer.fit(...)`
- prints final accuracy and learned parameters
- opens plots for training curves and the learned decision boundary

The example reports and visualizes:

- epoch-wise cost and accuracy
- learned linear decision boundary over the data

The learned boundary is linear, separability depends on data noise, and the plots are useful for verifying convergence.

## Example Output / Behavior

After training, a typical output looks like:

```text
Final training accuracy: 0.9800
Final parameters: {'W': [...], 'b': [...]}
```

Expected training behavior:

- `0.5*SSE` decreases over epochs
- accuracy rises toward `1.0`
- boundary separates most positive and negative samples

The script also displays two Matplotlib figures:

- ADALINE cost and accuracy by epoch
- 2D data with the learned linear decision boundary

## Mathematical Details

ADALINE trains on continuous outputs and applies thresholding for class decisions.  
For full derivations and update equations, see [docs/math_breakdown.md](docs/math_breakdown.md).

## Future Work

- add feature standardization utilities
- add mini-batch variants and momentum optimizer
- add unit tests for model and trainer
- add additional datasets beyond synthetic linear separation

## License

This project is licensed under the MIT License. See [`LICENSE`](LICENSE) for details.
