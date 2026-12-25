"""Configurable Shallow/Deep MLP in pure NumPy with L2, BatchNorm, and Dropout."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from .layers import (
    BCEWithLogitsLoss,
    BatchNorm1D,
    Dropout,
    Layer,
    Linear,
    _sigmoid_stable,
    build_activation,
)


class NeuralNetwork:
    """Configurable binary-classification MLP built on pure NumPy layers."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = (64,),
        activation: str = "relu",
        use_batchnorm: bool = False,
        dropout_rate: float = 0.0,
        l2_lambda: float = 0.0,
        seed: int = 42,
    ) -> None:
        if input_dim <= 0:
            raise ValueError("input_dim must be positive")
        if l2_lambda < 0:
            raise ValueError("l2_lambda must be non-negative")
        if not (0.0 <= dropout_rate < 1.0):
            raise ValueError("dropout_rate must be in [0, 1)")

        self.input_dim = int(input_dim)
        self.hidden_dims = [int(d) for d in hidden_dims]
        self.activation = activation
        self.use_batchnorm = bool(use_batchnorm)
        self.dropout_rate = float(dropout_rate)
        self.l2_lambda = float(l2_lambda)
        self.seed = int(seed)

        rng = np.random.default_rng(self.seed)
        init = "he" if activation.strip().lower() == "relu" else "xavier"

        self.layers: list[Layer] = []
        in_dim = self.input_dim
        for h_dim in self.hidden_dims:
            if h_dim <= 0:
                raise ValueError("All hidden dimensions must be positive")
            self.layers.append(Linear(in_dim, h_dim, init=init, rng=rng))
            if self.use_batchnorm:
                self.layers.append(BatchNorm1D(h_dim))
            self.layers.append(build_activation(activation))
            if self.dropout_rate > 0.0:
                self.layers.append(Dropout(self.dropout_rate, rng=rng))
            in_dim = h_dim

        # Output layer produces raw logits for BCEWithLogitsLoss.
        self.layers.append(Linear(in_dim, 1, init="xavier", rng=rng))
        self.criterion = BCEWithLogitsLoss()
        self._last_batch_size: int = 1

    def train(self) -> None:
        for layer in self.layers:
            layer.train()

    def eval(self) -> None:
        for layer in self.layers:
            layer.eval()

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        if training:
            self.train()
        else:
            self.eval()
        out = np.asarray(x, dtype=np.float64)
        self._last_batch_size = max(1, out.shape[0])
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def l2_penalty(self, batch_size: int) -> float:
        if self.l2_lambda == 0.0:
            return 0.0
        sq_sum = 0.0
        for layer in self.layers:
            if isinstance(layer, Linear):
                sq_sum += float(np.sum(layer.W * layer.W))
        return 0.5 * (self.l2_lambda / max(1, batch_size)) * sq_sum

    def compute_loss(self, logits: np.ndarray, targets: np.ndarray, include_l2: bool = True) -> float:
        data_loss = self.criterion.forward(logits, targets)
        if not include_l2:
            return data_loss
        return data_loss + self.l2_penalty(logits.shape[0])

    def backward(self, grad_out: np.ndarray | None = None) -> np.ndarray:
        grad = self.criterion.backward() if grad_out is None else grad_out
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        if self.l2_lambda > 0.0:
            coeff = self.l2_lambda / self._last_batch_size
            for layer in self.layers:
                if isinstance(layer, Linear):
                    layer.dW += coeff * layer.W
        return grad

    def params_and_grads(self) -> list[tuple[np.ndarray, np.ndarray]]:
        pairs: list[tuple[np.ndarray, np.ndarray]] = []
        for layer in self.layers:
            pairs.extend(layer.params_and_grads())
        return pairs

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return _sigmoid_stable(self.forward(x, training=False))

    def predict(self, x: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(x) >= threshold).astype(np.int64)

    def config(self) -> dict:
        return {
            "input_dim": self.input_dim,
            "hidden_dims": self.hidden_dims,
            "activation": self.activation,
            "use_batchnorm": self.use_batchnorm,
            "dropout_rate": self.dropout_rate,
            "l2_lambda": self.l2_lambda,
            "seed": self.seed,
        }

    def save_weights(self, path: str | Path) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {}
        for i, layer in enumerate(self.layers):
            if isinstance(layer, Linear):
                arrays[f"l{i}_W"] = layer.W
                arrays[f"l{i}_b"] = layer.b
            elif isinstance(layer, BatchNorm1D):
                arrays[f"l{i}_gamma"] = layer.gamma
                arrays[f"l{i}_beta"] = layer.beta
                arrays[f"l{i}_running_mean"] = layer.running_mean
                arrays[f"l{i}_running_var"] = layer.running_var
        np.savez(str(dest), **arrays)
        return dest

    def load_weights(self, path: str | Path) -> None:
        with np.load(str(path), allow_pickle=False) as data:
            for i, layer in enumerate(self.layers):
                if isinstance(layer, Linear):
                    layer.W[...] = data[f"l{i}_W"]
                    layer.b[...] = data[f"l{i}_b"]
                elif isinstance(layer, BatchNorm1D):
                    layer.gamma[...] = data[f"l{i}_gamma"]
                    layer.beta[...] = data[f"l{i}_beta"]
                    layer.running_mean[...] = data[f"l{i}_running_mean"]
                    layer.running_var[...] = data[f"l{i}_running_var"]
