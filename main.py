"""Train, evaluate and reload the maintenance classifier."""

import argparse
import json

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)


def main():
    """Run individual pipeline stages or the full training and reload workflow."""
    parser = argparse.ArgumentParser(
        description="Synthetic predictive maintenance ML pipeline"
    )
    parser.add_argument("step", choices=["prepare", "train", "evaluate", "load", "all"])
    parser.add_argument("--data", default="machine_data.csv", help="Input CSV path")
    parser.add_argument(
        "--model", default="models/maintenance_model.joblib", help="Model artifact path"
    )
    args = parser.parse_args()
    if args.step == "load":
        model = load_model(args.model)
        print("Loaded pipeline:", " -> ".join(model.named_steps))
        return
    X_train, X_test, y_train, y_test = prepare_data(args.data)
    if args.step == "prepare":
        print(f"Training: {len(X_train)} | Testing: {len(X_test)}")
        print("Training class counts:", y_train.value_counts().sort_index().to_dict())
        return
    if args.step in {"train", "all"}:
        model = train_model(X_train, y_train)
        print("Saved model:", save_model(model, args.model))
        if args.step == "train":
            return
    if args.step in {"evaluate", "all"}:
        model = load_model(args.model)
        print(json.dumps(evaluate_model(model, X_test, y_test), indent=2))


if __name__ == "__main__":
    main()
