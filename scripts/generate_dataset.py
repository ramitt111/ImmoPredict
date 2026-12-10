"""Regenerate the deterministic fictional housing CSV.

Usage: python -m scripts.generate_dataset --rows 1200 --seed 2026
"""
import argparse
from pathlib import Path
from immopredict.config import DEMO_CSV
from immopredict.data import generate_synthetic_housing


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=1200)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--output", type=Path, default=DEMO_CSV)
    a = p.parse_args()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    data = generate_synthetic_housing(a.rows, a.seed)
    data.to_csv(a.output, index=False)
    print(f"Generated {len(data)} fictional records at {a.output}")


if __name__ == "__main__":
    main()
