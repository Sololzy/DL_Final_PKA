"""Core neural network layers and loss implemented in pure NumPy."""
from __future__ import annotations

import numpy as np


class Layer:
    """Base class for differentiable neural network layers."""

    def __init__(self) -> None:
        self.training: bool = True

    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def params_and_grads(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return []

    def train(self) -> None:
        self.training = True

    def eval(self) -> None:
        self.training = False


class Linear(Layer):
    """Fully connected layer: y = x @ W + b."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        init: str = "he",
        rng: np.random.Generator | None = None,
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("in_features and out_features must be positive")
        gen = rng if rng is not None else np.random.default_rng()
        if init == "he":
            scale = np.sqrt(2.0 / in_features)
        elif init == "xavier":
            scale = np.sqrt(2.0 / (in_features + out_features))
        else:
            raise ValueError(f"Unsupported init scheme: {init}")

        self.W = (gen.standard_normal((in_features, out_features)) * scale).astype(np.float64)
        self.b = np.zeros((1, out_features), dtype=np.float64)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._x: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = np.asarray(x, dtype=np.float64)
        return self._x @ self.W + self.b

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        if self._x is None:
            raise RuntimeError("backward called before forward")
        self.dW[...] = self._x.T @ grad_out
        self.db[...] = np.sum(grad_out, axis=0, keepdims=True)
        return grad_out @ self.W.T

    def params_and_grads(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [(self.W, self.dW), (self.b, self.db)]


class ReLU(Layer):
    """Rectified Linear Unit activation."""

    def __init__(self) -> None:
        super().__init__()
        self._mask: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        self._mask = x_arr > 0.0
        return np.where(self._mask, x_arr, 0.0)

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        if self._mask is None:
            raise RuntimeError("backward called before forward")
        return grad_out * self._mask


def _sigmoid_stable(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid for arbitrary float arrays."""
    x_arr = np.asarray(x, dtype=np.float64)
    pos = x_arr >= 0
    out = np.empty_like(x_arr, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-x_arr[pos]))
    exp_x = np.exp(x_arr[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


class Sigmoid(Layer):
    """Sigmoid activation."""

    def __init__(self) -> None:
        super().__init__()
        self._out: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._out = _sigmoid_stable(x)
        return self._out

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        if self._out is None:
            raise RuntimeError("backward called before forward")
        return grad_out * self._out * (1.0 - self._out)


class Tanh(Layer):
    """Hyperbolic tangent activation."""

    def __init__(self) -> None:
        super().__init__()
        self._out: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._out = np.tanh(np.asarray(x, dtype=np.float64))
        return self._out

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        if self._out is None:
            raise RuntimeError("backward called before forward")
        return grad_out * (1.0 - self._out * self._out)


class BatchNorm1D(Layer):
    """1D Batch Normalization with running statistics for inference."""

    def __init__(self, num_features: int, momentum: float = 0.9, eps: float = 1e-5) -> None:
        super().__init__()
        if num_features <= 0:
            raise ValueError("num_features must be positive")
        if not (0.0 <= momentum <= 1.0):
            raise ValueError("momentum must be in [0, 1]")
        self.gamma = np.ones((1, num_features), dtype=np.float64)
        self.beta = np.zeros((1, num_features), dtype=np.float64)
        self.dgamma = np.zeros_like(self.gamma)
        self.dbeta = np.zeros_like(self.beta)
        self.running_mean = np.zeros((1, num_features), dtype=np.float64)
        self.running_var = np.ones((1, num_features), dtype=np.float64)
        self.momentum = momentum
        self.eps = eps
        self._cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        if self.training:
            mean = np.mean(x_arr, axis=0, keepdims=True)
            var = np.var(x_arr, axis=0, keepdims=True)
            inv_std = 1.0 / np.sqrt(var + self.eps)
            x_hat = (x_arr - mean) * inv_std
            self.running_mean = self.momentum * self.running_mean + (1.0 - self.momentum) * mean
            self.running_var = self.momentum * self.running_var + (1.0 - self.momentum) * var
            self._cache = (x_arr, mean, inv_std, x_hat)
        else:
            inv_std = 1.0 / np.sqrt(self.running_var + self.eps)
            x_hat = (x_arr - self.running_mean) * inv_std
            self._cache = (x_arr, self.running_mean, inv_std, x_hat)
        return self.gamma * x_hat + self.beta

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        if self._cache is None:
            raise RuntimeError("backward called before forward")
        _, _, inv_std, x_hat = self._cache
        n = grad_out.shape[0]
        self.dgamma[...] = np.sum(grad_out * x_hat, axis=0, keepdims=True)
        self.dbeta[...] = np.sum(grad_out, axis=0, keepdims=True)
        if not self.training:
            return grad_out * self.gamma * inv_std
        dx_hat = grad_out * self.gamma
        dx = (
            inv_std
            / n
            * (
                n * dx_hat
                - np.sum(dx_hat, axis=0, keepdims=True)
                - x_hat * np.sum(dx_hat * x_hat, axis=0, keepdims=True)
            )
        )
        return dx

    def params_and_grads(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [(self.gamma, self.dgamma), (self.beta, self.dbeta)]


class Dropout(Layer):
    """Inverted Dropout layer (active only during training)."""

    def __init__(self, rate: float = 0.5, rng: np.random.Generator | None = None) -> None:
        super().__init__()
        if not (0.0 <= rate < 1.0):
            raise ValueError("dropout rate must be in [0, 1)")
        self.rate = rate
        self.rng = rng if rng is not None else np.random.default_rng()
        self._mask: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        if not self.training or self.rate == 0.0:
            self._mask = None
            return x_arr
        keep_prob = 1.0 - self.rate
        self._mask = (self.rng.random(x_arr.shape) < keep_prob).astype(np.float64) / keep_prob
        return x_arr * self._mask

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        if not self.training or self.rate == 0.0 or self._mask is None:
            return grad_out
        return grad_out * self._mask


class BCEWithLogitsLoss:
    """Numerically stable binary cross-entropy loss operating on raw logits."""

    def __init__(self) -> None:
        self._probs: np.ndarray | None = None
        self._targets: np.ndarray | None = None

    def forward(self, logits: np.ndarray, targets: np.ndarray) -> float:
        z = np.asarray(logits, dtype=np.float64)
        y = np.asarray(targets, dtype=np.float64).reshape(z.shape)
        self._probs = _sigmoid_stable(z)
        self._targets = y
        loss = np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))
        return float(np.mean(loss))

    def backward(self) -> np.ndarray:
        if self._probs is None or self._targets is None:
            raise RuntimeError("backward called before forward")
        n = self._targets.size
        return (self._probs - self._targets) / n


def build_activation(name: str) -> Layer:
    key = name.strip().lower()
    if key == "relu":
        return ReLU()
    if key == "sigmoid":
        return Sigmoid()
    if key == "tanh":
        return Tanh()
    raise ValueError(f"Unsupported activation: {name}")
