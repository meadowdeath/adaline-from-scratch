# ADALINE - Mathematical Breakdown

## 1) Dataset and labels

Given samples:
- `X in R^(N x d)` with `d=2` in this project.

Label generation rule:
- `y = +1` if `x1 + x2 > 0`
- `y = -1` otherwise

So labels are encoded in `{-1, +1}`.

## 2) Model equations

ADALINE uses a linear neuron:

1. Net input:
   - `z = w^T x + b`
2. Activation:
   - `a = z` (identity)

For all samples:
- `y_hat = Xw + b`

Unlike Perceptron, ADALINE learns from continuous outputs `y_hat`.

## 3) Error and cost

Residual vector:
- `e = y - y_hat`

Cost used in the original code and this refactor:
- `J = 0.5 * sum_i e_i^2`

This is half of Sum of Squared Errors (half-SSE).

## 4) Batch update rule

For each epoch:

- `w <- w + eta * X^T e`
- `b <- b + eta * sum_i e_i`

Where:
- `eta` is learning rate.
- `e` is computed from current parameters.

This corresponds to gradient descent on squared error for a linear model.

## 5) Classification decision

Even though training is linear/continuous, class prediction is thresholded:

- `class = +1 if y_hat >= 0 else -1`

So ADALINE uses:
- continuous output for learning,
- hard threshold for final class labels.

## 6) Why ADALINE differs from Perceptron

- Perceptron updates based on misclassification only.
- ADALINE updates based on numeric residual magnitude.
- ADALINE therefore has a smooth cost surface (squared error), useful for gradient-based optimization.

## 7) Metrics tracked

Per epoch we record:
- `sse_half = 0.5 * sum(e^2)`
- `accuracy = mean(predicted_class == y)`

Expected behavior on this separable synthetic dataset:
- cost decreases over epochs,
- accuracy rises toward 1.0.

## 8) Common mistakes

- Using labels `{0,1}` without remapping to `{-1,+1}`.
- Confusing training output (`y_hat` continuous) with class output (thresholded).
- Using too large learning rate causing divergence.
- Forgetting that ADALINE expects 2D input matrix shape.
