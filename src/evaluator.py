"""
Robustness evaluator — measures model accuracy under adversarial attacks.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Callable, List

from .model import LogisticClassifier


@dataclass
class RobustnessResult:
    clean_accuracy:       float
    adversarial_accuracy: float
    attack_success_rate:  float
    mean_perturbation:    float

    def __str__(self) -> str:
        return (
            f"Clean acc: {self.clean_accuracy:.1%} | "
            f"Adv acc: {self.adversarial_accuracy:.1%} | "
            f"Attack success: {self.attack_success_rate:.1%} | "
            f"Mean ‖δ‖∞: {self.mean_perturbation:.4f}"
        )


class RobustnessEvaluator:
    """
    Evaluate model robustness by running an attack function on the test set.

    attack_fn(model, x, y) → x_adv
    """

    def __init__(
        self,
        model:     LogisticClassifier,
        attack_fn: Callable,
        **attack_kwargs,
    ) -> None:
        self._model      = model
        self._attack_fn  = attack_fn
        self._attack_kw  = attack_kwargs

    def evaluate(self, X: List[List[float]], y: List[int]) -> RobustnessResult:
        n = len(X)
        clean_correct = 0
        adv_correct   = 0
        attack_success = 0
        total_perturb  = 0.0

        for xi, yi in zip(X, y):
            # Clean prediction
            clean_pred = self._model.predict(xi)
            if clean_pred == yi:
                clean_correct += 1

            # Adversarial example
            x_adv = self._attack_fn(self._model, xi, yi, **self._attack_kw)
            adv_pred = self._model.predict(x_adv)
            if adv_pred == yi:
                adv_correct += 1
            else:
                attack_success += 1

            # Perturbation L∞ distance
            perturb = max(abs(a - b) for a, b in zip(x_adv, xi))
            total_perturb += perturb

        return RobustnessResult(
            clean_accuracy       = clean_correct / n,
            adversarial_accuracy = adv_correct / n,
            attack_success_rate  = attack_success / n,
            mean_perturbation    = total_perturb / n,
        )
