"""Batch predictions from a model previously produced by scripts.train.

Warning: NEVER deserialize untrusted .joblib files. Loading a pickle-like
artifact can execute code. Only open a model created by you locally.

Usage:
    python -m scripts.predict --input data/example_predictions.csv \
        --model artifacts/model.joblib --output artifacts/predictions.csv
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from immopredict.config import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--model", type=Path, default=Path("artifacts/model.joblib"))
    p.add_argument("--output", type=Path, default=Path("artifacts/predictions.csv"))
    args = p.parse_args()
    if not args.model.exists():
        p.error(f"Model not found: {args.model}. Run `python -m scripts.train` first.")
    frame = pd.read_csv(args.input)
    missing = sorted(set(FEATURES) - set(frame.columns))
    if missing:
        p.error("Required columns missing: " + ", ".join(missing))
    if frame.empty:
        p.error("At least one row required")
    X = frame.loc[:, FEATURES].copy()
    for col in NUMERIC_FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    for col in CATEGORICAL_FEATURES:
        X[col] = X[col].where(X[col].notna(), np.nan)
    # This is safe only if the model comes from a trusted source you control.
    artifact = joblib.load(args.model)
    if list(artifact.get("features", [])) != list(FEATURES):
        p.error("Model schema mismatch")
    estimates = artifact["model"].predict(artifact["preprocessor"].transform(X))
    out = frame.copy()
    out["predicted_price_tnd"] = np.round(estimates, 2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"Wrote {len(out)} predictions to {args.output}")


if __name__ == "__main__":
    main()
