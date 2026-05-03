"""
Simple logistic regression classifier — pure Python, no numpy.
"""
from __future__ import annotations
import math
import random
from typing import List, Tuple


def _dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-500.0, min(500.0, z))))


class LogisticClassifier:
    """
    Binary logistic regression trained with gradient descent.
    Labels must be 0 or 1.
    """

    def __init__(self, lr: float = 0.1, epochs: int = 100, seed: int = 42) -> None:
        self.lr     = lr
        self.epochs = epochs
        self._rng   = random.Random(seed)
        self.weights: List[float] = []
        self.bias:    float       = 0.0
        self._fitted = False

    def fit(self, X: List[List[float]], y: List[int]) -> "LogisticClassifier":
        n_feat = len(X[0])
        self.weights = [self._rng.gauss(0, 0.01) for _ in range(n_feat)]
        self.bias    = 0.0
        for _ in range(self.epochs):
            for xi, yi in zip(X, y):
                pred = _sigmoid(_dot(self.weights, xi) + self.bias)
                err  = pred - yi
                self.weights = [w - self.lr * err * xj for w, xj in zip(self.weights, xi)]
                self.bias   -= self.lr * err
        self._fitted = True
        return self

    def predict_proba(self, x: List[float]) -> float:
        """Return P(y=1 | x)."""
        if not self._fitted:
            raise RuntimeError("Call fit() first")
        return _sigmoid(_dot(self.weights, x) + self.bias)

    def predict(self, x: List[float]) -> int:
        return 1 if self.predict_proba(x) >= 0.5 else 0

    def score(self, X: List[List[float]], y: List[int]) -> float:
        correct = sum(self.predict(xi) == yi for xi, yi in zip(X, y))
        return correct / len(y) if y else 0.0

    def loss(self, x: List[float], y: int) -> float:
        """Cross-entropy loss for a single sample."""
        p = self.predict_proba(x)
        p = max(1e-10, min(1 - 1e-10, p))
        return -(y * math.log(p) + (1 - y) * math.log(1 - p))

    def gradient(self, x: List[float], y: int) -> Tuple[List[float], float]:
        """Return (weight_gradient, bias_gradient) for a single sample."""
        err = self.predict_proba(x) - y
        grad_w = [err * xi for xi in x]
        grad_b = err
        return grad_w, grad_b
