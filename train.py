"""Train and evaluate the ML extension against UCI's actual labels."""
import argparse
from wildfire_ml import train_and_save


def main():
    parser = argparse.ArgumentParser(description="Train wildfire condition classifier")
    parser.add_argument("--csv", default=None, help="Optional path to original UCI CSV")
    args = parser.parse_args()
    metrics = train_and_save(local_csv=args.csv)
    print("Training rows:", metrics["train_rows"])
    print("Test rows:", metrics["test_rows"])
    print("Test period:", metrics["test_start"], "through", metrics["test_end"])
    for name in ("random_forest", "logistic_regression_baseline"):
        scores = metrics[name]
        print(name, "accuracy:", round(scores["accuracy"], 3),
              "precision:", round(scores["precision"], 3),
              "recall:", round(scores["recall"], 3),
              "F1:", round(scores["f1"], 3),
              "ROC AUC:", scores["roc_auc"])
    print("Saved model and metrics to artifacts/")
    print("This is NOT a future wildfire prediction or safety warning.")


if __name__ == "__main__":
    main()
