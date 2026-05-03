# Adversarial ML Attacker

![Python](https://img.shields.io/badge/python-3.11-blue?logo=python)
![Tests](https://img.shields.io/badge/tests-18%20passed-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

Pure-Python adversarial machine learning framework — FGSM, PGD, and CW-L2 attacks on logistic regression classifiers, with robustness evaluation metrics. Zero external dependencies.

## Attacks

| Attack | Description |
|--------|-------------|
| FGSM | Fast Gradient Sign Method — single-step perturbation |
| PGD | Projected Gradient Descent — multi-step, stronger attack |
| CW-L2 | Carlini-Wagner L2 — minimise ‖δ‖₂ while misclassifying |

## Usage

```python
from src import LogisticClassifier, fgsm, pgd, RobustnessEvaluator

clf = LogisticClassifier(lr=0.1, epochs=100)
clf.fit(X_train, y_train)

x_adv = fgsm(clf, x, y, eps=0.1)
x_pgd = pgd(clf, x, y, eps=0.1, steps=20)

evaluator = RobustnessEvaluator(clf, pgd, eps=0.1, steps=20)
result = evaluator.evaluate(X_test, y_test)
print(result)
# Clean acc: 93.3% | Adv acc: 31.7% | Attack success: 68.3% | Mean ‖δ‖∞: 0.0998
```

## Running Tests

```bash
python -m pytest tests/ -q
```

## License

MIT
