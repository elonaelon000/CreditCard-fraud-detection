"""Command-line experiment entry point. Run from the project root."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fraud_detection.experiment import run_experiment


def main():
    parser = argparse.ArgumentParser(description="Train/evaluate fraud classifiers")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "raw" / "creditcard.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    run_experiment(args.data, args.output)


if __name__ == "__main__":
    main()
