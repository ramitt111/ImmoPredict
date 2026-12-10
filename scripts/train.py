"""Train reproducible models and optionally save a trusted local artifact.

Usage: python -m scripts.train --data data/tunisia_housing_SYNTHETIC.csv
"""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from immopredict.config import DEMO_CSV, FEATURES
from immopredict.model import fit_experiment


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEMO_CSV)
    p.add_argument("--test-size", type=float, default=.20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--report", type=Path, default=Path("artifacts/metrics.json"))
    p.add_argument("--model-path", type=Path, default=Path("artifacts/model.joblib"))
    p.add_argument("--learning-rate", type=float, default=.08)
    p.add_argument("--iterations", type=int, default=1600)
    args = p.parse_args()
    df = pd.read_csv(args.data)
    experiment = fit_experiment(
        df, test_size=args.test_size, seed=args.seed,
        learning_rate=args.learning_rate, max_iter=args.iterations,
    )
    report = {
        "data": str(args.data), "dataset_kind": "synthetic_demo_or_user_supplied",
        "n_rows": len(df), "test_size": args.test_size, "seed": args.seed,
        "metrics_on_unseen_test_set": experiment.metrics,
        "gradient_iterations": experiment.models["Gradient (maison)"].n_iter_,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "preprocessor": experiment.preprocessor,
        "model": experiment.models["MCO (scikit-learn)"],
        "features": list(FEATURES),
        "note": "Educational artifact; NEVER load untrusted joblib files",
    }, args.model_path)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Saved to {args.report} and {args.model_path}")


if __name__ == "__main__":
    main()
