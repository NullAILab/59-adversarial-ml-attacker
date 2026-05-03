"""Tests for adversarial ML attacker."""
from __future__ import annotations
import random
import unittest

from src.model import LogisticClassifier
from src.attacks import fgsm, pgd, carlini_wagner_l2
from src.evaluator import RobustnessEvaluator


def _make_dataset(n=100, seed=42):
    """Generate a linearly separable 2D dataset."""
    rng = random.Random(seed)
    X, y = [], []
    for _ in range(n):
        cls = rng.randint(0, 1)
        x1 = rng.uniform(0.6, 1.0) if cls == 1 else rng.uniform(0.0, 0.4)
        x2 = rng.uniform(0.6, 1.0) if cls == 1 else rng.uniform(0.0, 0.4)
        X.append([x1, x2])
        y.append(cls)
    return X, y


class TestLogisticClassifier(unittest.TestCase):

    def setUp(self):
        self.X, self.y = _make_dataset(n=80)
        self.clf = LogisticClassifier(lr=0.5, epochs=200, seed=0)
        self.clf.fit(self.X, self.y)

    def test_fit_returns_self(self):
        clf = LogisticClassifier()
        result = clf.fit([[0.0, 0.0], [1.0, 1.0]], [0, 1])
        self.assertIs(result, clf)

    def test_predict_returns_0_or_1(self):
        for xi in self.X[:5]:
            pred = self.clf.predict(xi)
            self.assertIn(pred, (0, 1))

    def test_predict_proba_in_range(self):
        for xi in self.X[:5]:
            p = self.clf.predict_proba(xi)
            self.assertGreaterEqual(p, 0.0)
            self.assertLessEqual(p, 1.0)

    def test_accuracy_above_chance(self):
        acc = self.clf.score(self.X, self.y)
        self.assertGreater(acc, 0.6)

    def test_gradient_returns_correct_shape(self):
        grad_w, grad_b = self.clf.gradient(self.X[0], self.y[0])
        self.assertEqual(len(grad_w), len(self.X[0]))
        self.assertIsInstance(grad_b, float)

    def test_unfitted_raises(self):
        clf = LogisticClassifier()
        with self.assertRaises(RuntimeError):
            clf.predict([0.0, 0.0])


class TestFGSM(unittest.TestCase):

    def setUp(self):
        self.X, self.y = _make_dataset(n=50)
        self.clf = LogisticClassifier(lr=0.5, epochs=200, seed=1)
        self.clf.fit(self.X, self.y)

    def test_fgsm_returns_same_shape(self):
        x = self.X[0]
        x_adv = fgsm(self.clf, x, self.y[0], eps=0.1)
        self.assertEqual(len(x_adv), len(x))

    def test_fgsm_bounded_by_eps(self):
        x = self.X[0]
        eps = 0.1
        x_adv = fgsm(self.clf, x, self.y[0], eps=eps)
        for xi, xa in zip(x, x_adv):
            self.assertLessEqual(abs(xa - xi), eps + 1e-6)

    def test_fgsm_clips_to_valid_range(self):
        x = self.X[0]
        x_adv = fgsm(self.clf, x, self.y[0], eps=0.5, x_min=0.0, x_max=1.0)
        for xa in x_adv:
            self.assertGreaterEqual(xa, 0.0)
            self.assertLessEqual(xa, 1.0)

    def test_fgsm_changes_prediction(self):
        # With large eps, FGSM should sometimes flip predictions
        flipped = 0
        for xi, yi in zip(self.X[:20], self.y[:20]):
            orig = self.clf.predict(xi)
            x_adv = fgsm(self.clf, xi, yi, eps=0.4)
            if self.clf.predict(x_adv) != orig:
                flipped += 1
        self.assertGreater(flipped, 0)


class TestPGD(unittest.TestCase):

    def setUp(self):
        self.X, self.y = _make_dataset(n=50)
        self.clf = LogisticClassifier(lr=0.5, epochs=200, seed=2)
        self.clf.fit(self.X, self.y)

    def test_pgd_returns_same_shape(self):
        x_adv = pgd(self.clf, self.X[0], self.y[0], eps=0.1, steps=5)
        self.assertEqual(len(x_adv), len(self.X[0]))

    def test_pgd_within_eps_ball(self):
        x = self.X[0]
        eps = 0.1
        x_adv = pgd(self.clf, x, self.y[0], eps=eps, steps=10)
        for xi, xa in zip(x, x_adv):
            self.assertLessEqual(abs(xa - xi), eps + 1e-6)

    def test_pgd_produces_adversarial_examples(self):
        # PGD with large eps should flip some predictions
        eps = 0.4
        flips = sum(
            1 for xi, yi in zip(self.X[:20], self.y[:20])
            if self.clf.predict(pgd(self.clf, xi, yi, eps=eps, steps=20)) != yi
        )
        # At least some predictions should be flipped with large eps
        self.assertGreater(flips, 0)


class TestRobustnessEvaluator(unittest.TestCase):

    def setUp(self):
        self.X, self.y = _make_dataset(n=60)
        self.clf = LogisticClassifier(lr=0.5, epochs=200, seed=3)
        self.clf.fit(self.X, self.y)

    def test_evaluate_returns_result(self):
        from src.evaluator import RobustnessResult
        evaluator = RobustnessEvaluator(self.clf, fgsm, eps=0.1)
        result = evaluator.evaluate(self.X[:20], self.y[:20])
        self.assertIsInstance(result, RobustnessResult)

    def test_clean_accuracy_in_range(self):
        evaluator = RobustnessEvaluator(self.clf, fgsm, eps=0.0)
        result = evaluator.evaluate(self.X, self.y)
        self.assertGreaterEqual(result.clean_accuracy, 0.0)
        self.assertLessEqual(result.clean_accuracy, 1.0)

    def test_attack_success_rate_in_range(self):
        evaluator = RobustnessEvaluator(self.clf, fgsm, eps=0.3)
        result = evaluator.evaluate(self.X[:20], self.y[:20])
        self.assertGreaterEqual(result.attack_success_rate, 0.0)
        self.assertLessEqual(result.attack_success_rate, 1.0)

    def test_mean_perturbation_nonnegative(self):
        evaluator = RobustnessEvaluator(self.clf, fgsm, eps=0.1)
        result = evaluator.evaluate(self.X[:10], self.y[:10])
        self.assertGreaterEqual(result.mean_perturbation, 0.0)

    def test_result_str(self):
        evaluator = RobustnessEvaluator(self.clf, fgsm, eps=0.1)
        result = evaluator.evaluate(self.X[:5], self.y[:5])
        s = str(result)
        self.assertIn("Clean acc", s)


if __name__ == "__main__":
    unittest.main()
