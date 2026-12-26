"""Command-line entry point for model training."""
import argparse
import json

from kc_house_price.modeling import train_and_evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate a King County house-price model.")
    parser.add_argument("--data", default="data/kc_house_data.csv", help="Path to the source CSV.")
    parser.add_argument("--model", default="models/house_price_pipeline.joblib", help="Output model path.")
    parser.add_argument("--metrics", default="reports/metrics.json", help="Output metrics JSON path.")
    parser.add_argument("--cv-folds", type=int, default=3, help="Number of training-only CV folds.")
    args = parser.parse_args()
    report = train_and_evaluate(args.data, args.model, args.metrics, cv_folds=args.cv_folds)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
