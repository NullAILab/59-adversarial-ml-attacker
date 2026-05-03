"""
Adversarial attack implementations — FGSM and PGD.
Pure Python, no numpy.
"""
from __future__ import annotations
import math
from typing import List

from .model import LogisticClassifier


def _sign(x: float) -> float:
    if x > 0:   return  1.0
    if x < 0:   return -1.0
    return 0.0


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _l_inf_norm(delta: List[float]) -> float:
    return max(abs(d) for d in delta) if delta else 0.0


def _l2_norm(delta: List[float]) -> float:
    return math.sqrt(sum(d * d for d in delta))


def fgsm(
    model: LogisticClassifier,
    x:     List[float],
    y:     int,
    eps:   float = 0.1,
    x_min: float = 0.0,
    x_max: float = 1.0,
) -> List[float]:
    """
    Fast Gradient Sign Method (FGSM).

    Computes: x_adv = clip(x + eps * sign(∇_x L(x, y)), x_min, x_max)
    """
    grad_w, _ = model.gradient(x, y)
    return [_clip(xi + eps * _sign(gi), x_min, x_max)
            for xi, gi in zip(x, grad_w)]


def pgd(
    model:   LogisticClassifier,
    x:       List[float],
    y:       int,
    eps:     float = 0.1,
    alpha:   float = 0.01,
    steps:   int   = 20,
    x_min:   float = 0.0,
    x_max:   float = 1.0,
) -> List[float]:
    """
    Projected Gradient Descent (PGD) — multi-step FGSM with projection.

    Iteratively applies FGSM steps and projects back onto the ε-ball.
    """
    x_adv = list(x)
    for _ in range(steps):
        # Gradient step
        grad_w, _ = model.gradient(x_adv, y)
        x_adv = [xi + alpha * _sign(gi) for xi, gi in zip(x_adv, grad_w)]
        # Project onto ε-ball around original x
        x_adv = [_clip(xi, oi - eps, oi + eps) for xi, oi in zip(x_adv, x)]
        # Clip to valid range
        x_adv = [_clip(xi, x_min, x_max) for xi in x_adv]
    return x_adv


def carlini_wagner_l2(
    model:  LogisticClassifier,
    x:      List[float],
    y:      int,
    lr:     float = 0.01,
    steps:  int   = 50,
    c:      float = 1.0,
    x_min:  float = 0.0,
    x_max:  float = 1.0,
) -> List[float]:
    """
    Simplified CW L2 attack — minimise ||δ||_2 + c * loss(x+δ, 1-y).
    Uses gradient descent on the perturbation δ.
    """
    delta = [0.0] * len(x)
    target = 1 - y  # targeted: push towards wrong class
    for _ in range(steps):
        x_adv = [_clip(xi + di, x_min, x_max) for xi, di in zip(x, delta)]
        grad_w, _ = model.gradient(x_adv, target)
        # Minimise: ||delta||_2 + c * loss  → grad includes both terms
        for j in range(len(delta)):
            l2_grad  = delta[j] / (_l2_norm(delta) + 1e-8)
            adv_grad = -grad_w[j]   # gradient of -loss (maximise prob of target)
            delta[j] -= lr * (l2_grad + c * adv_grad)
        delta = [_clip(xi + di, x_min, x_max) - xi for xi, di in zip(x, delta)]
    return [_clip(xi + di, x_min, x_max) for xi, di in zip(x, delta)]
