# Codebook: Data and AI Skill Requirements in Business Job Postings

## 1. Task
You code one job posting at a time for the skills it requires of the person hired. Read the full job posting carefully and assign **one** category (`none`, `data`, or `ai`) based strictly on the definitions and decision rules below.

---

## 2. Categories

| LLM `code` | Human numeric code | Definition: The posting requires the applicant to have or use ... | Typical cues (illustrative, not exhaustive) |
| :--- | :---: | :--- | :--- |
| `none` | `0` | **No data analytics or AI skill.** General business, administrative, sales, communication, management, or basic office software use without quantitative analysis or AI tool use. | Communication, scheduling, CRM updates, general Microsoft Office / basic spreadsheets, customer service. |
| `data` | `1` | **Data or quantitative analytics skills.** Analysing data, building quantitative models or forecasts in spreadsheets, querying databases, building business-intelligence dashboards, or applying statistical methods. | Excel financial/quantitative modelling, pivot tables, SQL, Power BI, Tableau, Looker, dashboards, R/Python for data analysis, econometrics, A/B testing, statistics. |
| `ai` | `2` | **Artificial intelligence, machine learning, or generative-AI skills or tool use.** Using generative-AI assistants in workflows, prompt engineering, or building, deploying, or evaluating machine-learning / AI models. | ChatGPT, Microsoft Copilot, Claude, Gemini, large language models (LLMs), generative AI, prompt engineering, machine learning, deep learning, NLP. |

---

## 3. Decision Rules

1. **Code the job, not the company:** Statements describing the employer, its products, or its industry (for example, *"Join our AI-powered retail platform"* or *"We are a data-driven organisation"*) count as **`none` (`0`)** unless the applicant's own responsibilities or requirements involve data or AI skills.
2. **Data entry is not data analysis:** Routine typing, logging records, maintaining spreadsheets without analysis, or processing forms counts as **`none` (`0`)**.
3. **Required or preferred job skills both count; negated skills do not:** If a skill is listed as a requirement, qualification, responsibility, or *"nice to have / preferred"* for the role, count it. If the posting explicitly states the skill is **not** needed (for example, *"No AI or coding experience required"*), do **not** count that negated mention.
4. **Highest level wins:** If a posting requires both `data` skills (e.g., SQL and Power BI) and `ai` skills (e.g., using ChatGPT to draft reports), assign **`ai` (`2`)**.

---

## 4. Output Schema (for Automated / LLM Coding)

Return a single JSON object matching this exact schema:

- `code`: one of `"none"`, `"data"`, or `"ai"` (corresponding to human codes `0`, `1`, `2`).
- `evidence`: a short verbatim quote (1 sentence or phrase, up to 25 words) from the posting that justifies the assigned code; if `code` is `"none"`, quote the core responsibility or a misleading phrase you ruled out (or `""` if none).
- `confidence`: a number between `0.0` and `1.0` indicating how clearly the posting fits the assigned category under the rules above.
