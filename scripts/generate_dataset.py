"""Générer le jeu de données immobilier de démonstration."""
import argparse
from pathlib import Path
from immopredict.config import DEMO_CSV
from immopredict.data import generate_demo_housing


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=1200)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--output", type=Path, default=DEMO_CSV)
    a = p.parse_args()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    data = generate_demo_housing(a.rows, a.seed)
    data.to_csv(a.output, index=False)
    print(f"Jeu de données généré : {len(data)} lignes dans {a.output}")


if __name__ == "__main__":
    main()
