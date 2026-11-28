# Data & Label Contract (`data/`)

This folder stores the lightweight workshop sample (~3,000 rows) and pre-computed label/prediction tables so every Google Colab notebook runs out-of-the-box without external credentials.

> **Important:** Do **not** commit the raw full-size Kaggle CSVs (`postings.csv` / `job_postings.csv`, ~124,000 rows) to Git. Place raw downloads in `data/raw/` (ignored by `.gitignore`).

## Tracked Files & Schemas

| File | Primary Key | Columns | Produced By |
| :--- | :--- | :--- | :--- |
| `postings_sample.csv` | `job_id` | `job_id`, `title`, `company_name`, `occupation`, `experience_level`, `formatted_work_type`, `location`, `salary_annual_usd` (nullable), `split` (`train` \| `gold` \| `unlabelled`), `description` | `scripts/prepare_sample.py` |
| `train_labels.csv` | `job_id` | `job_id`, `code` (`0` / `1` / `2`), `label_source`, `audited` | `scripts/run_llm_labels.py` + human audit |
| `gold_labels.csv` | `job_id` | `job_id`, `code` (`0` / `1` / `2`), `n_coders`, `agreed` | Stand-in builder gold set (replaceable at 12:30 with merged 10:15 attendee annotations) |
| `llm_labels.csv` | `job_id` | `job_id`, `code` (`0` / `1` / `2`), `label_str` (`none` / `data` / `ai`), `evidence`, `confidence`, `model`, `run_date` | `scripts/run_llm_labels.py` |
| `predictions_<method>.csv` | `job_id` | `job_id`, `predicted_code` (`0` / `1` / `2`) | Notebooks `01`–`04` (`dict`, `logit`, `lda`, `llm`) |

## Label Encoding

All methods map onto the same ordinal variable:
- `0` = **None** (no data or AI skill required of the applicant; includes company-only AI taglines and pure data entry)
- `1` = **Data** (Excel modelling, SQL, BI dashboards such as Power BI / Tableau, statistical analysis)
- `2` = **AI** (AI, machine learning, or generative-AI skills/tool use required in the role; overrides `1` when both appear)

## Source Attribution

Derived from the [LinkedIn Job Postings (2023–2024)](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings) dataset compiled by Arshkon (`CC0: Public Domain`), filtered to non-tech business occupations.
