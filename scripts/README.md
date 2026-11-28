# Builder & Data-Prep Scripts (`scripts/`)

This folder holds standalone Python scripts run **before** (or behind the scenes during) the workshop in local **VS Code**. Attendees do not need to run anything in `scripts/`.

## Planned Scripts

1. **`prepare_sample.py`** — Reads the raw Kaggle LinkedIn `postings.csv` (and optional `companies.csv`) from `data/raw/`, filters to non-tech business occupations using transparent title keyword rules, normalises annual USD salaries (`Hourly` / `Monthly` / `Yearly`), applies light structural cleaning (`text_clean`), assigns stratified `train` / `gold` / `unlabelled` splits, and writes `data/postings_sample.csv`.
2. **`run_llm_labels.py`** — Calls an OpenAI-compatible structured-output endpoint (OpenAI / Gemini / Groq) with `prompts/codebook_prompt.md` at `temperature=0`, saving auditable batches to `data/llm_labels.csv` and generating starter training candidates for human review (`data/train_labels.csv`).
3. **`consolidate_gold_labels.py`** — Merges exported 10:15 attendee annotation responses, computes inter-coder agreement (Cohen's $\kappa$ on overlapping postings), resolves ties, and writes `data/gold_labels.csv`.
