# Measurement Codebook & Prompts (`prompts/`)

This folder contains `codebook_prompt.md` — the single written measurement instrument shared verbatim between:
1. **Human annotators** during the 10:15–10:30 gold-standard coding session, and
2. **The zero-shot Large Language Model** in `scripts/run_llm_labels.py` and Notebook `04_zero_shot_llm_demo.ipynb`.

## Four-Part Prompt Structure

1. **Task:** Code one job posting at a time for the skills required of the person hired.
2. **Categories:**
   - `none` (`0`): No data analytics or AI skill required.
   - `data` (`1`): Data or analytics skills required (Excel modelling, SQL, Power BI, Tableau, dashboards, statistics).
   - `ai` (`2`): AI, machine-learning, or generative-AI skills or daily tool use required (e.g., ChatGPT, Copilot, LLMs, prompt engineering, ML models).
3. **Decision Rules:**
   - **Code the job, not the company:** *"We are an AI-powered company"* without an applicant skill requirement is `none` (`0`).
   - **Data entry is not data analysis:** Routine typing/record-keeping is `none` (`0`).
   - **Highest level wins:** A role requiring both SQL (`data`) and ChatGPT (`ai`) is coded `ai` (`2`).
4. **Structured Output Schema:** JSON object `{ "code": "none" | "data" | "ai", "evidence": "<short verbatim quote>", "confidence": 0.0–1.0 }`.
