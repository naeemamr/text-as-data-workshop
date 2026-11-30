"""
Run zero-shot codebook labelling with an OpenAI-compatible LLM API
(Google Gemini AI Studio, OpenAI, or Groq) on data/postings_sample.csv.

Features for reliable batch runs on free/paid tiers:
- Reads the exact shared human/machine codebook from prompts/codebook_prompt.md.
- Priority ordering: codes the 100 human gold_labels.csv rows FIRST (unblocking
  Notebook 04 scoring in ~7.5 min at 15 RPM), then postings with valid USD
  salaries (unblocking Notebook 05's salary regression), then the rest.
- Resumable: skips job_ids already saved in data/llm_labels.csv and checkpoints
  every 10 postings.
- Distinguishes per-minute rate limits (sleeps 35s and retries) from daily
  Free Tier quota exhaustion (saves progress cleanly and exits).

Usage in VS Code terminal:
  export LLM_API_KEY="your-key-here"
  python scripts/run_llm_labels.py --splits all --sleep 4.5
"""

import argparse
from datetime import date
import os
from pathlib import Path
import time
from typing import Literal

import pandas as pd
from openai import OpenAI, RateLimitError, APIError
from pydantic import BaseModel


REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CSV_PATH = REPO_ROOT / "data" / "postings_sample.csv"
GOLD_CSV_PATH = REPO_ROOT / "data" / "gold_labels.csv"
CODEBOOK_PATH = REPO_ROOT / "prompts" / "codebook_prompt.md"
LLM_LABELS_PATH = REPO_ROOT / "data" / "llm_labels.csv"
TRAIN_LABELS_PATH = REPO_ROOT / "data" / "train_labels.csv"

LABEL_TO_INT = {"none": 0, "data": 1, "ai": 2}


class DailyQuotaExhaustedError(RuntimeError):
    """Raised when a Free Tier daily request quota (RPD) is exhausted."""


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

    for attempt in range(1, 8):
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
        except RateLimitError as err:
            err_text = str(getattr(err, "body", err))
            if "PerDay" in err_text or "per day" in err_text.lower():
                raise DailyQuotaExhaustedError(
                    f"Daily Free Tier quota exhausted for model '{model_name}': {err_text}"
                ) from err
            wait_seconds = 35
            print(
                f"  [Attempt {attempt}/7] Per-minute rate limit hit; sleeping {wait_seconds}s ...",
                flush=True,
            )
            time.sleep(wait_seconds)
        except APIError as err:
            wait_seconds = 10 * attempt
            print(
                f"  [Attempt {attempt}/7] Transient API error ({err}); sleeping {wait_seconds}s ...",
                flush=True,
            )
            time.sleep(wait_seconds)

    raise RuntimeError("Failed to obtain a valid structured response after 7 attempts.")


def prioritize_rows(target_df: pd.DataFrame) -> pd.DataFrame:
    """Order rows: (1) gold_labels.csv, (2) rows with salary_annual_usd, (3) rest."""
    gold_ids = set()
    if GOLD_CSV_PATH.exists():
        gold_ids = set(pd.read_csv(GOLD_CSV_PATH)["job_id"].astype(int).tolist())

    ordered = target_df.copy()
    is_gold = ordered["job_id"].isin(gold_ids)
    has_salary = ordered["salary_annual_usd"].notna()

    ordered["_priority"] = 2
    ordered.loc[has_salary, "_priority"] = 1
    ordered.loc[is_gold, "_priority"] = 0

    ordered = ordered.sort_values("_priority", kind="mergesort").drop(columns=["_priority"])
    return ordered


def export_starter_train_csv(sample_df: pd.DataFrame, llm_df: pd.DataFrame) -> None:
    """Write starter data/train_labels.csv only if no human-coded file exists yet."""
    if TRAIN_LABELS_PATH.exists():
        existing_train = pd.read_csv(TRAIN_LABELS_PATH)
        if "audited" in existing_train.columns and existing_train["audited"].any():
            print(f"Skipping {TRAIN_LABELS_PATH} (human-audited labels already present).", flush=True)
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
    print(f"Updated {TRAIN_LABELS_PATH} with {len(merged)} training rows.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch zero-shot codebook labelling.")
    parser.add_argument(
        "--splits",
        default="all",
        help="Comma-separated splits to label ('gold', 'gold,train', or 'all').",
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
        default=4.5,
        help="Seconds between calls (4.5s = ~13 RPM, safely below Gemini Free Tier 15 RPM).",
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
    model_name = os.environ.get("LLM_MODEL", "gemini-3.5-flash-lite").strip()

    sample_df = pd.read_csv(SAMPLE_CSV_PATH)
    codebook_text = CODEBOOK_PATH.read_text(encoding="utf-8")

    if args.splits.strip().lower() == "all":
        target_df = sample_df.copy()
    else:
        wanted_splits = [s.strip() for s in args.splits.split(",") if s.strip()]
        target_df = sample_df.loc[sample_df["split"].isin(wanted_splits)].copy()

    target_df = prioritize_rows(target_df)

    if LLM_LABELS_PATH.exists():
        existing_df = pd.read_csv(LLM_LABELS_PATH)
        done_ids = set(existing_df["job_id"].astype(int).tolist())
        rows_buffer = existing_df.to_dict(orient="records")
    else:
        done_ids = set()
        rows_buffer = []

    todo_df = target_df.loc[~target_df["job_id"].isin(done_ids)].copy()
    if args.limit > 0:
        todo_df = todo_df.head(args.limit)

    print(
        f"Model: {model_name} | Already labelled: {len(done_ids):,} | "
        f"Queued this run: {len(todo_df):,}",
        flush=True,
    )

    client = OpenAI(api_key=api_key, base_url=base_url, max_retries=0)
    today_str = date.today().isoformat()

    for counter, (_, row) in enumerate(todo_df.iterrows(), start=1):
        t_call = time.time()
        posting_input = f"Job Title: {row['title']}\n\nJob Description:\n{row['description']}"
        try:
            result = code_single_posting(client, model_name, codebook_text, posting_input)
        except DailyQuotaExhaustedError as quota_err:
            out_df = pd.DataFrame(rows_buffer)
            if len(out_df) > 0:
                out_df.to_csv(LLM_LABELS_PATH, index=False)
            print(f"\nSTOPPED CLEANLY ({len(out_df):,} rows saved): {quota_err}", flush=True)
            return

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

        if counter % 10 == 0 or counter == len(todo_df):
            out_df = pd.DataFrame(rows_buffer)
            out_df.to_csv(LLM_LABELS_PATH, index=False)
            print(
                f"  Saved checkpoint: {counter}/{len(todo_df)} new rows ({len(out_df):,} total).",
                flush=True,
            )

        elapsed = time.time() - t_call
        remaining_sleep = args.sleep - elapsed
        if remaining_sleep > 0 and counter < len(todo_df):
            time.sleep(remaining_sleep)

    final_llm_df = pd.DataFrame(rows_buffer)
    if len(final_llm_df) > 0:
        final_llm_df.to_csv(LLM_LABELS_PATH, index=False)
        export_starter_train_csv(sample_df, final_llm_df)
        print(f"Completed run! Total rows in {LLM_LABELS_PATH}: {len(final_llm_df):,}", flush=True)


if __name__ == "__main__":
    main()
