"""
Build the ~3,000-row workshop dataset (data/postings_sample.csv) from the raw
Kaggle LinkedIn postings CSV (data/raw/postings.csv).

Design choices (documented for the methods section):
1. Non-tech business filter: Keep postings whose title matches one of six
   business occupation groups (Analyst, Consulting, Finance, HR, Marketing,
   Operations) after excluding software/IT/engineering, clinical, and manual
   trade titles.
2. Deduplication: Drop near-duplicate repostings sharing the same
   (company_name, title, first 300 characters of description).
3. Corpus sample (N = 3,000): Draw an equal stratified random sample of 500
   postings per occupation (random_state = 2026) so every business field is
   represented equally and corpus-wide prevalence / salary regressions are
   not distorted by AI oversampling.
4. Salary cleaning (salary_annual_usd): Retain Kaggle's annualized
   normalized_salary only when currency == "USD" and the annualized figure lies
   between $15,000 and $500,000. Raw entries of $0 (which cause log(0) = -inf)
   and hourly-vs-yearly entry errors up to $535.6M are set to NaN.
5. Split assignment (train = 350, gold = 150, unlabelled = 2,500): Because rare
   AI skills appear in ~2-4% of business ads, a purely uniform 150-row gold set
   would contain only ~4 AI postings. Following Slide 112, we oversample broad
   AI/data/decoy cues (wider than the 6-word starter dictionary) when assigning
   rows inside the 3,000-posting sample to `gold` and `train`, while keeping
   the 3,000-row corpus itself an un-oversampled occupation-stratified draw.
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_CSV_PATH = REPO_ROOT / "data" / "raw" / "postings.csv"
OUTPUT_CSV_PATH = REPO_ROOT / "data" / "postings_sample.csv"

RANDOM_SEED = 2026
POSTINGS_PER_OCCUPATION = 500
MIN_ANNUAL_USD = 15_000.0
MAX_ANNUAL_USD = 500_000.0

# 1. Exclude software/IT/engineering, clinical healthcare, and manual trades
EXCLUDED_TITLE_PATTERN = re.compile(
    r"\b(?:"
    r"software|developer|devops|fullstack|full[- ]stack|frontend|front[- ]end|"
    r"backend|back[- ]end|cloud|cyber|security|network|systems? admin|"
    r"it support|help ?desk|database admin|dba|data engineer|"
    r"machine learning engineer|ml engineer|ai engineer|platform engineer|"
    r"site reliability|sre|qa engineer|test engineer|firmware|embedded|hardware|"
    r"mechanical|electrical|civil|chemical|"
    r"nurse|nursing|physician|clinical|therapist|pharmacist|dental|medical|surgeon|veterinar|"
    r"driver|warehouse|technician|mechanic|electrician|plumber|cook|chef|cashier|barista|janitor"
    r")\b",
    flags=re.IGNORECASE,
)

# 2. Six non-tech business occupation groups (evaluated in order)
OCCUPATION_PATTERNS = [
    (
        "Analyst",
        re.compile(
            r"\b(?:"
            r"business analyst|data analyst|operations analyst|reporting analyst|"
            r"insights analyst|bi analyst|business intelligence|pricing analyst|"
            r"revenue analyst|commercial analyst|research analyst|management analyst|"
            r"program analyst|policy analyst|marketing analyst|financial analyst|hr analyst"
            r")\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "Marketing",
        re.compile(
            r"\b(?:"
            r"marketing|brand|seo|sem|social media|content strategist|copywriter|"
            r"growth|public relations|communications manager|digital media|"
            r"advertising|market research"
            r")\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "Finance",
        re.compile(
            r"\b(?:"
            r"finance|financial|accountant|accounting|auditor|audit|tax|treasury|"
            r"controller|fp&a|bookkeeper|credit analyst|underwriter|wealth|"
            r"investment|payroll|actuar"
            r")\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "HR",
        re.compile(
            r"\b(?:"
            r"human resources|hr|recruiter|recruiting|talent acquisition|"
            r"people operations|hris|compensation|benefits|onboarding|"
            r"employee relations|learning and development"
            r")\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "Consulting",
        re.compile(
            r"\b(?:"
            r"consultant|consulting|advisory|strategy manager|"
            r"strategic initiatives|management consultant|business transformation"
            r")\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "Operations",
        re.compile(
            r"\b(?:"
            r"operations manager|business operations|supply chain|procurement|"
            r"logistics|project manager|program manager|product manager|"
            r"account manager|account executive|sales manager|"
            r"business development|customer success|office manager|"
            r"executive assistant|administrative assistant"
            r")\b",
            flags=re.IGNORECASE,
        ),
    ),
]

# 3. Broad screening cues used ONLY to stratify train/gold split assignment
#    (intentionally much broader than Slide 50's 6-term starter dictionary)
BROAD_AI_CUE_PATTERN = re.compile(
    r"\b(?:"
    r"ai|artificial intelligence|machine learning|generative ai|genai|"
    r"chatgpt|gpt|openai|claude|gemini|llm|llms|large language model|"
    r"copilot|prompt|prompting|deep learning|natural language processing|nlp"
    r")\b",
    flags=re.IGNORECASE,
)

BROAD_DATA_CUE_PATTERN = re.compile(
    r"\b(?:"
    r"sql|power bi|tableau|looker|dashboard|dashboards|statistics|statistical|"
    r"data analysis|data analytics|econometrics|regression|forecasting|"
    r"financial modeling|financial modelling|pivot tables|vlookup|r|python"
    r")\b",
    flags=re.IGNORECASE,
)


def assign_occupations(titles: pd.Series) -> pd.Series:
    """Map job titles to one of the 6 business occupations, or NaN if excluded/unmatched."""
    clean_titles = titles.fillna("")
    is_excluded = clean_titles.str.contains(EXCLUDED_TITLE_PATTERN)

    occupation = pd.Series(index=titles.index, dtype="object")
    for group_name, pattern in OCCUPATION_PATTERNS:
        unassigned = occupation.isna()
        matches_group = (~is_excluded) & clean_titles.str.contains(pattern)
        occupation.loc[unassigned & matches_group] = group_name

    return occupation


def clean_annual_salary(df: pd.DataFrame) -> pd.Series:
    """Keep plausible USD annualized salaries in [$15,000, $500,000]; set invalid/missing to NaN."""
    is_usd = df["currency"] == "USD"
    in_plausible_range = df["normalized_salary"].between(MIN_ANNUAL_USD, MAX_ANNUAL_USD)
    valid_mask = is_usd & in_plausible_range

    salary_usd = pd.Series(np.nan, index=df.index, dtype="float64")
    salary_usd.loc[valid_mask] = df.loc[valid_mask, "normalized_salary"].round(2)
    return salary_usd


def assign_splits(sample_df: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
    """
    Partition the 3,000-row sample into:
      - gold:       150 rows (oversampling broad AI & data cues so rare-class F1 is reliable)
      - train:      350 rows (oversampling broad AI & data cues so LogisticRegression can learn)
      - unlabelled: 2,500 rows
    """
    descriptions = sample_df["description"].fillna("")
    has_ai_cue = descriptions.str.contains(BROAD_AI_CUE_PATTERN)
    has_data_cue = (~has_ai_cue) & descriptions.str.contains(BROAD_DATA_CUE_PATTERN)
    has_no_cue = (~has_ai_cue) & (~has_data_cue)

    ai_indices = rng.permutation(sample_df.index[has_ai_cue].to_numpy())
    data_indices = rng.permutation(sample_df.index[has_data_cue].to_numpy())
    none_indices = rng.permutation(sample_df.index[has_no_cue].to_numpy())

    # Allocate enough AI-cue rows to gold (35) and train (55) without exhausting the sample
    n_ai_gold = min(35, len(ai_indices) // 3)
    n_ai_train = min(55, len(ai_indices) - n_ai_gold)

    n_data_gold = 50
    n_data_train = 115

    n_none_gold = 150 - n_ai_gold - n_data_gold
    n_none_train = 350 - n_ai_train - n_data_train

    gold_idx = np.concatenate([
        ai_indices[:n_ai_gold],
        data_indices[:n_data_gold],
        none_indices[:n_none_gold],
    ])
    train_idx = np.concatenate([
        ai_indices[n_ai_gold : n_ai_gold + n_ai_train],
        data_indices[n_data_gold : n_data_gold + n_data_train],
        none_indices[n_none_gold : n_none_gold + n_none_train],
    ])

    split = pd.Series("unlabelled", index=sample_df.index, dtype="object")
    split.loc[gold_idx] = "gold"
    split.loc[train_idx] = "train"
    return split


def main() -> None:
    if not RAW_CSV_PATH.exists():
        raise FileNotFoundError(
            f"Raw Kaggle CSV not found at {RAW_CSV_PATH}. "
            "Place postings.csv in data/raw/postings.csv before running this script."
        )

    columns_to_load = [
        "job_id",
        "company_name",
        "title",
        "description",
        "location",
        "formatted_work_type",
        "formatted_experience_level",
        "currency",
        "pay_period",
        "normalized_salary",
    ]
    print(f"Reading {RAW_CSV_PATH} ...")
    raw_df = pd.read_csv(RAW_CSV_PATH, usecols=columns_to_load, low_memory=False)
    print(f"Loaded {len(raw_df):,} total postings.")

    # Drop rows with missing or very short descriptions (< 200 characters, ~30 words)
    char_lengths = raw_df["description"].fillna("").str.len()
    raw_df = raw_df.loc[char_lengths >= 200].copy()

    # Filter to non-tech business occupations
    raw_df["occupation"] = assign_occupations(raw_df["title"])
    biz_df = raw_df.loc[raw_df["occupation"].notna()].copy()

    # Deduplicate reposted ads
    biz_df["desc_prefix"] = biz_df["description"].str.slice(0, 300)
    biz_df = biz_df.drop_duplicates(subset=["company_name", "title", "desc_prefix"]).copy()
    print(f"Filtered to {len(biz_df):,} unique non-tech business postings.")

    # Draw 500 postings per occupation (6 * 500 = 3,000 postings)
    sampled_parts = []
    for occupation_name, _ in OCCUPATION_PATTERNS:
        group_df = biz_df.loc[biz_df["occupation"] == occupation_name]
        if len(group_df) < POSTINGS_PER_OCCUPATION:
            raise ValueError(
                f"Occupation '{occupation_name}' only has {len(group_df)} rows "
                f"(need {POSTINGS_PER_OCCUPATION})."
            )
        sampled_group = group_df.sample(n=POSTINGS_PER_OCCUPATION, random_state=RANDOM_SEED)
        sampled_parts.append(sampled_group)

    sample_df = pd.concat(sampled_parts, ignore_index=True)

    # Shuffle row order reproducibly so occupations are interleaved
    sample_df = sample_df.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)

    # Clean salary and experience level
    sample_df["salary_annual_usd"] = clean_annual_salary(sample_df)
    sample_df["experience_level"] = sample_df["formatted_experience_level"].fillna("Not specified")

    # Assign train / gold / unlabelled splits
    rng = np.random.default_rng(RANDOM_SEED)
    sample_df["split"] = assign_splits(sample_df, rng)

    # Select final clean column order matching the workshop data contract
    output_columns = [
        "job_id",
        "title",
        "company_name",
        "occupation",
        "experience_level",
        "formatted_work_type",
        "location",
        "salary_annual_usd",
        "split",
        "description",
    ]
    final_df = sample_df[output_columns].copy()

    OUTPUT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(OUTPUT_CSV_PATH, index=False)

    size_mb = OUTPUT_CSV_PATH.stat().st_size / (1024 * 1024)
    print(f"\nSaved {len(final_df):,} rows to {OUTPUT_CSV_PATH} ({size_mb:.2f} MB)")
    print("\nOccupation counts:")
    print(final_df["occupation"].value_counts().sort_index())
    print("\nSplit counts:")
    print(final_df["split"].value_counts())
    print(
        f"\nValid salary_annual_usd rows: {final_df['salary_annual_usd'].notna().sum():,} "
        f"({final_df['salary_annual_usd'].notna().mean() * 100:.1f}%)"
    )


if __name__ == "__main__":
    main()
