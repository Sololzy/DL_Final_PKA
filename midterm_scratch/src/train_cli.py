"""CLI entry point for training and ablating pure NumPy neural networks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data_loader import load_dataset
from .network import NeuralNetwork
from .optimizers import build_optimizer
from .trainer import Trainer, save_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing train/ and val/ folders")
    parser.add_argument("--image-size", type=int, default=32, help="Square resize dimension (default: 32)")
    parser.add_argument("--grayscale", action="store_true", help="Load images as 1-channel grayscale")
    parser.add_argument("--hidden", type=int, nargs="*", default=[64], help="Hidden layer sizes (e.g. --hidden 128 64)")
    parser.add_argument("--activation", type=str, default="relu", choices=["relu", "tanh", "sigmoid"])
    parser.add_argument("--batchnorm", action="store_true", help="Enable BatchNorm1D after each hidden Linear layer")
    parser.add_argument("--dropout", type=float, default=0.0, help="Dropout rate in [0, 1)")
    parser.add_argument("--l2", type=float, default=0.0, help="L2 regularization strength")
    parser.add_argument("--optimizer", type=str, default="adam", choices=["sgd", "momentum", "rmsprop", "adam"])
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("midterm_scratch/outputs/numpy_run"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bundle = load_dataset(
        args.data_dir,
        image_size=(args.image_size, args.image_size),
        grayscale=args.grayscale,
        standardize=True,
    )
    x_train = bundle["X_train"]
    y_train = bundle["y_train"]
    x_val = bundle["X_val"]
    y_val = bundle["y_val"]

    model = NeuralNetwork(
        input_dim=x_train.shape[1],
        hidden_dims=args.hidden,
        activation=args.activation,
        use_batchnorm=args.batchnorm,
        dropout_rate=args.dropout,
        l2_lambda=args.l2,
        seed=args.seed,
    )
    optimizer = build_optimizer(args.optimizer, lr=args.lr)
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        batch_size=args.batch_size,
        epochs=args.epochs,
        seed=args.seed,
    )
    results = trainer.fit(x_train, y_train, x_val, y_val, verbose=True)

    args.output.mkdir(parents=True, exist_ok=True)
    history_path = save_results(results, args.output / "results.json")
    weights_path = model.save_weights(args.output / "weights.npz")
    print(f"Saved results to {history_path}")
    print(f"Saved weights to {weights_path}")
    print("Final val metrics:", json.dumps(results["final_val_metrics"], indent=2))


if __name__ == "__main__":
    main()
