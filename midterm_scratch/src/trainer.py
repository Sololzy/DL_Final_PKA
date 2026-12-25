"""Training loop and history export for pure NumPy neural networks."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .data_loader import batch_iterator
from .metrics import compute_metrics
from .network import NeuralNetwork
from .optimizers import Optimizer


class Trainer:
    """Mini-batch trainer tracking train/val metrics per epoch."""

    def __init__(
        self,
        model: NeuralNetwork,
        optimizer: Optimizer,
        batch_size: int = 32,
        epochs: int = 50,
        seed: int = 42,
    ) -> None:
        if batch_size <= 0 or epochs <= 0:
            raise ValueError("batch_size and epochs must be positive")
        self.model = model
        self.optimizer = optimizer
        self.batch_size = int(batch_size)
        self.epochs = int(epochs)
        self.rng = np.random.default_rng(seed)

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        threshold: float = 0.5,
        verbose: bool = False,
    ) -> dict[str, object]:
        x_tr = np.asarray(x_train, dtype=np.float64)
        y_tr = np.asarray(y_train, dtype=np.float64).reshape(-1, 1)

        history: dict[str, list[float | None]] = {
            "epoch": [],
            "train_loss": [],
            "train_accuracy": [],
            "train_f1": [],
            "val_loss": [],
            "val_accuracy": [],
            "val_precision": [],
            "val_recall": [],
            "val_f1": [],
            "val_fpr": [],
        }

        val_metrics: dict[str, int | float | None] | None = None
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            batch_losses: list[float] = []
            for xb, yb in batch_iterator(x_tr, y_tr, self.batch_size, shuffle=True, rng=self.rng):
                logits = self.model.forward(xb, training=True)
                loss = self.model.compute_loss(logits, yb, include_l2=True)
                self.model.backward()
                self.optimizer.step(self.model.params_and_grads())
                batch_losses.append(loss)

            train_logits = self.model.forward(x_tr, training=False)
            train_loss = float(np.mean(batch_losses))
            train_pred = (train_logits >= 0.0).astype(np.int64)
            train_m = compute_metrics(y_tr, train_pred)

            history["epoch"].append(float(epoch))
            history["train_loss"].append(train_loss)
            history["train_accuracy"].append(train_m["accuracy"])
            history["train_f1"].append(train_m["f1"])

            if x_val is not None and y_val is not None:
                y_va = np.asarray(y_val, dtype=np.float64).reshape(-1, 1)
                val_logits = self.model.forward(x_val, training=False)
                val_loss = self.model.compute_loss(val_logits, y_va, include_l2=False)
                val_pred = self.model.predict(x_val, threshold=threshold)
                val_metrics = compute_metrics(y_va, val_pred)
                history["val_loss"].append(val_loss)
                history["val_accuracy"].append(val_metrics["accuracy"])
                history["val_precision"].append(val_metrics["precision"])
                history["val_recall"].append(val_metrics["recall"])
                history["val_f1"].append(val_metrics["f1"])
                history["val_fpr"].append(val_metrics["false_positive_rate"])
            else:
                for key in ("val_loss", "val_accuracy", "val_precision", "val_recall", "val_f1", "val_fpr"):
                    history[key].append(None)

            if verbose and (epoch == 1 or epoch % 10 == 0 or epoch == self.epochs):
                msg = f"Epoch {epoch:03d}/{self.epochs} | train_loss={train_loss:.4f} | train_acc={train_m['accuracy']:.4f}"
                if val_metrics is not None and history["val_loss"][-1] is not None:
                    msg += (
                        f" | val_loss={history['val_loss'][-1]:.4f}"
                        f" | val_acc={val_metrics['accuracy']:.4f}"
                        f" | val_f1={val_metrics['f1']:.4f}"
                    )
                print(msg)

        return {
            "config": self.model.config(),
            "optimizer": self.optimizer.__class__.__name__,
            "lr": self.optimizer.lr,
            "batch_size": self.batch_size,
            "epochs": self.epochs,
            "history": history,
            "final_train_metrics": compute_metrics(y_tr, self.model.predict(x_tr, threshold=threshold)),
            "final_val_metrics": val_metrics,
        }


def save_results(results: dict[str, object], path: str | Path) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(results, indent=2), encoding="utf8")
    return dest
