"""
Consolidate raw human annotations (e.g. exported from the 10:15–10:30 Google
Form / Sheet) into data/gold_labels.csv and report Cohen's kappa on double-coded
postings.

Expected input CSV columns:
  - coder_id : identifier or email/initials for the annotator
  - job_id   : integer LinkedIn posting ID matching data/postings_sample.csv
  - code     : integer 0 (None), 1 (Data), or 2 (AI)

Usage:
  python scripts/consolidate_gold_labels.py data/raw/attendee_annotations.csv
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_GOLD_PATH = REPO_ROOT / "data" / "gold_labels.csv"


def compute_pairwise_kappa(ratings_df: pd.DataFrame) -> float:
    """Compute unweighted Cohen's kappa across all postings coded by >= 2 coders."""
    counts = ratings_df.groupby("job_id")["code"].count()
    overlap_ids = counts[counts >= 2].index

    first_codes = []
    second_codes = []
    for job_id in overlap_ids:
        codes = ratings_df.loc[ratings_df["job_id"] == job_id, "code"].to_numpy()
        first_codes.append(int(codes[0]))
        second_codes.append(int(codes[1]))

    if len(first_codes) == 0:
        return float("nan")
    return float(cohen_kappa_score(first_codes, second_codes))


def resolve_majority_code(codes: pd.Series, rng: np.random.Generator) -> tuple[int, int, bool]:
    """Return (resolved_code, n_coders, all_agreed). Ties break conservatively toward the lower code."""
    n_coders = int(len(codes))
    value_counts = codes.value_counts()
    max_votes = int(value_counts.iloc[0])
    tied_codes = sorted(value_counts[value_counts == max_votes].index.tolist())
    resolved_code = int(tied_codes[0])
    agreed = len(codes.unique()) == 1
    return resolved_code, n_coders, agreed


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge attendee gold annotations.")
    parser.add_argument("input_csv", type=Path, help="Path to raw annotations CSV.")
    args = parser.parse_args()

    raw_df = pd.read_csv(args.input_csv)
    required_cols = {"coder_id", "job_id", "code"}
    missing = required_cols - set(raw_df.columns)
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {sorted(missing)}")

    raw_df["code"] = raw_df["code"].astype(int)
    kappa_3class = compute_pairwise_kappa(raw_df)

    # Also compute binary AI vs not-AI kappa (matching Slide 45)
    binary_df = raw_df.copy()
    binary_df["code"] = (binary_df["code"] == 2).astype(int)
    kappa_ai_binary = compute_pairwise_kappa(binary_df)

    rng = np.random.default_rng(2026)
    records = []
    for job_id, group in raw_df.groupby("job_id", sort=True):
        resolved_code, n_coders, agreed = resolve_majority_code(group["code"], rng)
        records.append(
            {
                "job_id": int(job_id),
                "code": resolved_code,
                "n_coders": n_coders,
                "agreed": agreed,
            }
        )

    gold_df = pd.DataFrame(records)
    gold_df.to_csv(OUTPUT_GOLD_PATH, index=False)

    print(f"Saved {len(gold_df):,} consolidated gold labels to {OUTPUT_GOLD_PATH}")
    print(f"Double-coded postings: {(gold_df['n_coders'] >= 2).sum():,}")
    print(f"Cohen's kappa (3-class 0/1/2): {kappa_3class:.3f}")
    print(f"Cohen's kappa (AI vs not-AI):  {kappa_ai_binary:.3f}")
    print("\nGold label distribution:")
    print(gold_df["code"].value_counts().sort_index())


if __name__ == "__main__":
    main()
