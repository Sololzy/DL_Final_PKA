"""Unit tests and numerical gradient checks for pure NumPy neural network."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from midterm_scratch.src.data_loader import Standardizer, load_dataset
from midterm_scratch.src.layers import (
    BCEWithLogitsLoss,
    BatchNorm1D,
    Dropout,
    Linear,
    ReLU,
    Sigmoid,
    Tanh,
)
from midterm_scratch.src.metrics import compute_metrics
from midterm_scratch.src.network import NeuralNetwork
from midterm_scratch.src.optimizers import build_optimizer
from midterm_scratch.src.trainer import Trainer, save_results


def _numerical_grad_array(fn, arr: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    grad = np.zeros_like(arr, dtype=np.float64)
    it = np.nditer(arr, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        old = arr[idx]
        arr[idx] = old + eps
        pos = float(fn())
        arr[idx] = old - eps
        neg = float(fn())
        arr[idx] = old
        grad[idx] = (pos - neg) / (2.0 * eps)
        it.iternext()
    return grad


def _max_rel_error(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.maximum(1e-8, np.maximum(np.abs(a), np.abs(b)))
    return float(np.max(np.abs(a - b) / denom))


class TestLayersAndGradients(unittest.TestCase):
    def test_linear_gradient(self) -> None:
        rng = np.random.default_rng(0)
        layer = Linear(4, 3, rng=rng)
        x = rng.standard_normal((5, 4))
        w_out = rng.standard_normal((5, 3))

        out = layer.forward(x)
        dx = layer.backward(w_out)

        num_dx = _numerical_grad_array(lambda: np.sum(layer.forward(x) * w_out), x)
        num_dW = _numerical_grad_array(lambda: np.sum(layer.forward(x) * w_out), layer.W)
        num_db = _numerical_grad_array(lambda: np.sum(layer.forward(x) * w_out), layer.b)

        self.assertLess(_max_rel_error(dx, num_dx), 1e-6)
        self.assertLess(_max_rel_error(layer.dW, num_dW), 1e-6)
        self.assertLess(_max_rel_error(layer.db, num_db), 1e-6)
        self.assertEqual(out.shape, (5, 3))

    def test_activations_gradient(self) -> None:
        rng = np.random.default_rng(1)
        x = rng.standard_normal((4, 3))
        # Avoid exact 0 for ReLU finite differences.
        x[np.abs(x) < 1e-2] = 0.25
        w_out = rng.standard_normal((4, 3))

        for layer in (ReLU(), Sigmoid(), Tanh()):
            layer.forward(x)
            dx = layer.backward(w_out)
            num_dx = _numerical_grad_array(lambda l=layer: np.sum(l.forward(x) * w_out), x)
            self.assertLess(_max_rel_error(dx, num_dx), 1e-6, msg=type(layer).__name__)

    def test_batchnorm_gradient_and_eval_mode(self) -> None:
        rng = np.random.default_rng(2)
        bn = BatchNorm1D(4, momentum=0.5)
        x = rng.standard_normal((6, 4)) * 2.0 + 1.5
        w_out = rng.standard_normal((6, 4))

        bn.train()
        bn.forward(x)
        dx = bn.backward(w_out)

        # Save running stats so numerical perturbations don't distort them (train mode doesn't read them).
        num_dx = _numerical_grad_array(lambda: np.sum(bn.forward(x) * w_out), x)
        num_dg = _numerical_grad_array(lambda: np.sum(bn.forward(x) * w_out), bn.gamma)
        num_db = _numerical_grad_array(lambda: np.sum(bn.forward(x) * w_out), bn.beta)

        self.assertLess(_max_rel_error(dx, num_dx), 1e-5)
        self.assertLess(_max_rel_error(bn.dgamma, num_dg), 1e-5)
        self.assertLess(_max_rel_error(bn.dbeta, num_db), 1e-5)

        bn.eval()
        r_mean_before = bn.running_mean.copy()
        _ = bn.forward(x)
        np.testing.assert_array_equal(bn.running_mean, r_mean_before)

    def test_dropout_train_vs_eval(self) -> None:
        rng = np.random.default_rng(3)
        drop = Dropout(rate=0.5, rng=rng)
        x = np.ones((1000, 10))
        drop.train()
        out_train = drop.forward(x)
        self.assertGreater(np.mean(out_train == 0.0), 0.4)
        self.assertAlmostEqual(float(np.mean(out_train)), 1.0, delta=0.05)

        drop.eval()
        out_eval = drop.forward(x)
        np.testing.assert_array_equal(out_eval, x)

    def test_bce_logits_gradient(self) -> None:
        rng = np.random.default_rng(4)
        loss_fn = BCEWithLogitsLoss()
        z = rng.standard_normal((8, 1))
        y = rng.integers(0, 2, size=(8, 1)).astype(np.float64)
        loss_fn.forward(z, y)
        dz = loss_fn.backward()
        num_dz = _numerical_grad_array(lambda: loss_fn.forward(z, y), z)
        self.assertLess(_max_rel_error(dz, num_dz), 1e-6)


class TestNetworkOptimizersAndPipeline(unittest.TestCase):
    def test_full_network_gradient_with_l2_and_batchnorm(self) -> None:
        rng = np.random.default_rng(10)
        x = rng.standard_normal((8, 5))
        y = rng.integers(0, 2, size=(8, 1)).astype(np.float64)
        net = NeuralNetwork(
            input_dim=5,
            hidden_dims=(6, 4),
            activation="tanh",
            use_batchnorm=True,
            dropout_rate=0.0,
            l2_lambda=0.05,
            seed=10,
        )
        logits = net.forward(x, training=True)
        _ = net.compute_loss(logits, y, include_l2=True)
        net.backward()

        for param, grad in net.params_and_grads():
            num_grad = _numerical_grad_array(
                lambda: net.compute_loss(net.forward(x, training=True), y, include_l2=True),
                param,
            )
            self.assertLess(_max_rel_error(grad, num_grad), 1e-4)

    def test_all_four_optimizers_reduce_loss(self) -> None:
        rng = np.random.default_rng(20)
        x = rng.standard_normal((40, 6))
        y = (x[:, 0] + 0.5 * x[:, 1] > 0).astype(np.float64).reshape(-1, 1)

        configs = [
            ("sgd", 0.2),
            ("momentum", 0.1),
            ("rmsprop", 0.02),
            ("adam", 0.03),
        ]
        for opt_name, lr in configs:
            net = NeuralNetwork(input_dim=6, hidden_dims=(16, 8), activation="relu", seed=7)
            opt = build_optimizer(opt_name, lr=lr)
            trainer = Trainer(net, opt, batch_size=20, epochs=25, seed=7)
            res = trainer.fit(x, y)
            losses = res["history"]["train_loss"]
            self.assertLess(losses[-1], losses[0] * 0.5, msg=f"{opt_name} did not converge")
            self.assertGreaterEqual(res["final_train_metrics"]["accuracy"], 0.85, msg=opt_name)

    def test_weights_save_load_roundtrip(self) -> None:
        rng = np.random.default_rng(30)
        x = rng.standard_normal((10, 4))
        net1 = NeuralNetwork(input_dim=4, hidden_dims=(8, 4), use_batchnorm=True, seed=5)
        net1.forward(x, training=True)
        pred1 = net1.predict_proba(x)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.npz"
            net1.save_weights(path)
            net2 = NeuralNetwork(input_dim=4, hidden_dims=(8, 4), use_batchnorm=True, seed=99)
            net2.load_weights(path)
            pred2 = net2.predict_proba(x)
            np.testing.assert_allclose(pred1, pred2, rtol=1e-12, atol=1e-12)

    def test_metrics_exact(self) -> None:
        y_true = np.array([0, 0, 1, 1, 1])
        y_pred = np.array([0, 1, 0, 1, 1])
        m = compute_metrics(y_true, y_pred)
        self.assertEqual((m["TN"], m["FP"], m["FN"], m["TP"]), (1, 1, 1, 2))
        self.assertAlmostEqual(m["accuracy"], 0.6)
        self.assertAlmostEqual(m["precision"], 2 / 3)
        self.assertAlmostEqual(m["recall"], 2 / 3)
        self.assertAlmostEqual(m["f1"], 2 / 3)
        self.assertAlmostEqual(m["false_positive_rate"], 0.5)

    def test_end_to_end_image_folder_training(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split, n_per_class in (("train", 6), ("val", 4)):
                for cls, val in (("OFF", 30), ("ON", 220)):
                    folder = root / split / cls
                    folder.mkdir(parents=True, exist_ok=True)
                    for i in range(n_per_class):
                        img = np.full((16, 16, 3), val, dtype=np.uint8)
                        cv2.imwrite(str(folder / f"{i}.png"), img)

            bundle = load_dataset(root, image_size=(8, 8), grayscale=True, standardize=True)
            self.assertIsInstance(bundle["scaler"], Standardizer)
            net = NeuralNetwork(
                input_dim=bundle["X_train"].shape[1],
                hidden_dims=(16,),
                use_batchnorm=True,
                dropout_rate=0.1,
                l2_lambda=0.001,
                seed=42,
            )
            opt = build_optimizer("adam", lr=0.05)
            trainer = Trainer(net, opt, batch_size=6, epochs=15, seed=42)
            res = trainer.fit(bundle["X_train"], bundle["y_train"], bundle["X_val"], bundle["y_val"])
            self.assertEqual(res["final_val_metrics"]["accuracy"], 1.0)
            out_json = save_results(res, root / "out" / "results.json")
            self.assertTrue(out_json.is_file())


if __name__ == "__main__":
    unittest.main()
