"""
Run zero-shot codebook labelling with an OpenAI-compatible LLM API
(OpenAI, Google Gemini, or Groq) on data/postings_sample.csv.

Features for reliable batch runs on free/paid tiers:
- Reads the exact shared human/machine codebook from prompts/codebook_prompt.md.
- Resumable: skips job_ids already saved in data/llm_labels.csv.
- Supports labelling priority splits first (--splits gold,train -> 500 rows)
  before labelling the remaining 2,500 unlabelled rows (--splits all).
- Automatic retry on HTTP 429 rate-limit errors.

Usage in VS Code terminal:
  export LLM_API_KEY="your-key-here"
  # Optional provider overrides (defaults to Google Gemini OpenAI-compatible endpoint):
  export LLM_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai/"
  export LLM_MODEL="gemini-2.5-flash"

  # Step 1: Label gold + train splits first (500 rows)
  python scripts/run_llm_labels.py --splits gold,train

  # Step 2: Label remaining corpus rows (up to all 3,000 rows)
  python scripts/run_llm_labels.py --splits all
"""

import argparse
from datetime import date
import json
import os
from pathlib import Path
import time
from typing import Literal

import pandas as pd
from openai import OpenAI, RateLimitError, APIError
from pydantic import BaseModel


REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CSV_PATH = REPO_ROOT / "data" / "postings_sample.csv"
CODEBOOK_PATH = REPO_ROOT / "prompts" / "codebook_prompt.md"
LLM_LABELS_PATH = REPO_ROOT / "data" / "llm_labels.csv"
TRAIN_LABELS_PATH = REPO_ROOT / "data" / "train_labels.csv"

LABEL_TO_INT = {"none": 0, "data": 1, "ai": 2}


class PostingLabel(BaseModel):
    code: Literal["none", "data", "ai"]
    evidence: str
    confidence: float


def code_single_posting(
    client: OpenAI,
    model_name: str,
    codebook_text: str,
    posting_text: str,
) -> PostingLabel:
    """Call the LLM at temperature=0 and validate against PostingLabel."""
    messages = [
        {"role": "system", "content": codebook_text},
        {"role": "user", "content": posting_text},
    ]

    for attempt in range(1, 6):
        try:
            response = client.chat.completions.parse(
                model=model_name,
                temperature=0,
                messages=messages,
                response_format=PostingLabel,
            )
            parsed = response.choices[0].message.parsed
            if parsed is not None:
                return parsed
        except (RateLimitError, APIError) as err:
            wait_seconds = 5 * attempt
            print(f"  [Attempt {attempt}/5] API/rate-limit warning ({err}); sleeping {wait_seconds}s ...")
            time.sleep(wait_seconds)

    raise RuntimeError("Failed to obtain a valid structured response after 5 attempts.")


def export_starter_train_csv(sample_df: pd.DataFrame, llm_df: pd.DataFrame) -> None:
    """Write starter data/train_labels.csv only if no human-coded file exists yet."""
    if TRAIN_LABELS_PATH.exists():
        existing_train = pd.read_csv(TRAIN_LABELS_PATH)
        if "audited" in existing_train.columns and existing_train["audited"].any():
            print(f"Skipping {TRAIN_LABELS_PATH} (human-audited labels already present).")
            return

    train_jobs = sample_df.loc[sample_df["split"] == "train", ["job_id", "title", "occupation"]]
    merged = train_jobs.merge(
        llm_df[["job_id", "code", "label_str", "evidence", "confidence", "model"]],
        on="job_id",
        how="inner",
    )
    if len(merged) == 0:
        return

    merged["label_source"] = "llm_prelabel:" + merged["model"].astype(str)
    merged["audited"] = False
    merged.to_csv(TRAIN_LABELS_PATH, index=False)
    print(f"Updated {TRAIN_LABELS_PATH} with {len(merged)} training rows ready for human audit.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch zero-shot codebook labelling.")
    parser.add_argument(
        "--splits",
        default="gold,train",
        help="Comma-separated splits to label ('gold,train' or 'all').",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional max number of new postings to label in this run (0 = no limit).",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.2,
        help="Seconds to pause between API calls (increase for strict free-tier limits).",
    )
    args = parser.parse_args()

    api_key = os.environ.get("LLM_API_KEY", "").strip()
    if not api_key:
        raise EnvironmentError(
            "Environment variable LLM_API_KEY is not set. "
            "Export LLM_API_KEY in your terminal before running this script."
        )

    base_url = os.environ.get(
        "LLM_BASE_URL",
        "https://generativelanguage.googleapis.com/v1beta/openai/",
    ).strip()
    model_name = os.environ.get("LLM_MODEL", "gemini-2.5-flash").strip()

    sample_df = pd.read_csv(SAMPLE_CSV_PATH)
    codebook_text = CODEBOOK_PATH.read_text(encoding="utf-8")

    if args.splits.strip().lower() == "all":
        target_df = sample_df.copy()
    else:
        wanted_splits = [s.strip() for s in args.splits.split(",") if s.strip()]
        target_df = sample_df.loc[sample_df["split"].isin(wanted_splits)].copy()

    if LLM_LABELS_PATH.exists():
        existing_df = pd.read_csv(LLM_LABELS_PATH)
        done_ids = set(existing_df["job_id"].tolist())
        rows_buffer = existing_df.to_dict(orient="records")
    else:
        done_ids = set()
        rows_buffer = []

    todo_df = target_df.loc[~target_df["job_id"].isin(done_ids)].copy()
    if args.limit > 0:
        todo_df = todo_df.head(args.limit)

    print(
        f"Model: {model_name} | Already labelled: {len(done_ids):,} | "
        f"Queued this run: {len(todo_df):,}"
    )

    client = OpenAI(api_key=api_key, base_url=base_url)
    today_str = date.today().isoformat()

    for counter, (_, row) in enumerate(todo_df.iterrows(), start=1):
        posting_input = f"Job Title: {row['title']}\n\nJob Description:\n{row['description']}"
        result = code_single_posting(client, model_name, codebook_text, posting_input)

        rows_buffer.append(
            {
                "job_id": int(row["job_id"]),
                "code": LABEL_TO_INT[result.code],
                "label_str": result.code,
                "evidence": result.evidence,
                "confidence": round(float(result.confidence), 3),
                "model": model_name,
                "run_date": today_str,
            }
        )

        if counter % 20 == 0 or counter == len(todo_df):
            out_df = pd.DataFrame(rows_buffer)
            out_df.to_csv(LLM_LABELS_PATH, index=False)
            print(f"  Saved checkpoint: {counter}/{len(todo_df)} new rows ({len(out_df):,} total).")

        if args.sleep > 0:
            time.sleep(args.sleep)

    final_llm_df = pd.DataFrame(rows_buffer)
    if len(final_llm_df) > 0:
        final_llm_df.to_csv(LLM_LABELS_PATH, index=False)
        export_starter_train_csv(sample_df, final_llm_df)


if __name__ == "__main__":
    main()
