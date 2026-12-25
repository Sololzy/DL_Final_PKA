"""Optimizers for pure NumPy neural networks (SGD, Momentum, RMSProp, Adam)."""
from __future__ import annotations

import numpy as np


class Optimizer:
    """Base optimizer updating parameters in place."""

    def __init__(self, lr: float) -> None:
        if lr <= 0:
            raise ValueError("learning rate must be positive")
        self.lr = float(lr)

    def step(self, params_and_grads: list[tuple[np.ndarray, np.ndarray]]) -> None:
        raise NotImplementedError


class SGD(Optimizer):
    """Vanilla stochastic gradient descent."""

    def step(self, params_and_grads: list[tuple[np.ndarray, np.ndarray]]) -> None:
        for param, grad in params_and_grads:
            param -= self.lr * grad


class Momentum(Optimizer):
    """SGD with classical momentum."""

    def __init__(self, lr: float = 0.01, beta: float = 0.9) -> None:
        super().__init__(lr)
        if not (0.0 <= beta < 1.0):
            raise ValueError("beta must be in [0, 1)")
        self.beta = float(beta)
        self._velocity: dict[int, np.ndarray] = {}

    def step(self, params_and_grads: list[tuple[np.ndarray, np.ndarray]]) -> None:
        for idx, (param, grad) in enumerate(params_and_grads):
            v = self._velocity.get(idx)
            if v is None:
                v = np.zeros_like(param)
                self._velocity[idx] = v
            v[...] = self.beta * v + grad
            param -= self.lr * v


class RMSProp(Optimizer):
    """RMSProp adaptive learning rate optimizer."""

    def __init__(self, lr: float = 0.001, beta: float = 0.9, eps: float = 1e-8) -> None:
        super().__init__(lr)
        if not (0.0 <= beta < 1.0):
            raise ValueError("beta must be in [0, 1)")
        self.beta = float(beta)
        self.eps = float(eps)
        self._cache: dict[int, np.ndarray] = {}

    def step(self, params_and_grads: list[tuple[np.ndarray, np.ndarray]]) -> None:
        for idx, (param, grad) in enumerate(params_and_grads):
            sq = self._cache.get(idx)
            if sq is None:
                sq = np.zeros_like(param)
                self._cache[idx] = sq
            sq[...] = self.beta * sq + (1.0 - self.beta) * (grad * grad)
            param -= self.lr * grad / (np.sqrt(sq) + self.eps)


class Adam(Optimizer):
    """Adam optimizer with bias correction."""

    def __init__(
        self,
        lr: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        super().__init__(lr)
        if not (0.0 <= beta1 < 1.0 and 0.0 <= beta2 < 1.0):
            raise ValueError("beta1 and beta2 must be in [0, 1)")
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self._m: dict[int, np.ndarray] = {}
        self._v: dict[int, np.ndarray] = {}
        self._t = 0

    def step(self, params_and_grads: list[tuple[np.ndarray, np.ndarray]]) -> None:
        self._t += 1
        b1_corr = 1.0 - self.beta1**self._t
        b2_corr = 1.0 - self.beta2**self._t
        for idx, (param, grad) in enumerate(params_and_grads):
            m = self._m.get(idx)
            v = self._v.get(idx)
            if m is None or v is None:
                m = np.zeros_like(param)
                v = np.zeros_like(param)
                self._m[idx] = m
                self._v[idx] = v
            m[...] = self.beta1 * m + (1.0 - self.beta1) * grad
            v[...] = self.beta2 * v + (1.0 - self.beta2) * (grad * grad)
            m_hat = m / b1_corr
            v_hat = v / b2_corr
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def build_optimizer(name: str, lr: float, **kwargs) -> Optimizer:
    key = name.strip().lower()
    if key == "sgd":
        return SGD(lr=lr)
    if key == "momentum":
        return Momentum(lr=lr, **kwargs)
    if key == "rmsprop":
        return RMSProp(lr=lr, **kwargs)
    if key == "adam":
        return Adam(lr=lr, **kwargs)
    raise ValueError(f"Unsupported optimizer: {name}. Choose from sgd, momentum, rmsprop, adam.")
