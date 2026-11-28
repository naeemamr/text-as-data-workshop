# Text as Data: Quantitative Text Analysis for Management & Business Research

Materials for the one-day hands-on workshop **Text as Data: Quantitative Text Analysis for Management & Business Research** (Wednesday, 2 December 2026).

- **Lectures:** Dr. Nadeen Omar
- **Research Question:** *Do non-tech business jobs (marketing, finance, HR, operations, consulting, analyst roles) ask for AI and data skills, and is there an advertised salary premium?*
- **Shared Codebook:** Every method targets the same 3-level measurement scale (`0 = None`, `1 = Data`, `2 = AI`) and is benchmarked against human-coded gold postings.

---

## Workshop Schedule

| Time | Session | Focus |
| :--- | :--- | :--- |
| 09:00–09:25 | Opening | Why text as data, counting vs. reading, research question, live LLM preview |
| 09:25–10:15 | Lecture 1 · Foundations | Corpus design, preprocessing trade-offs, DFM, TF-IDF, embeddings, validity |
| 10:15–10:30 | Hands-on · Annotation | Attendees hand-code postings using the shared codebook (gold standard) |
| 10:45–11:45 | Lecture 2 · The Toolkit | Dictionaries, supervised classification, topic models (LDA), zero-shot LLMs |
| 12:30–14:30 | Hands-on Lab | Live Python code-along across Notebooks `00`–`04` in Google Colab |
| 14:30–15:00 | Comparison & Discussion | Cross-method F1 comparison & advertised salary-premium regression (`05`) |

---

## Lab Notebooks (12:30–15:00)

Every notebook runs standalone in **Google Colab** (no local installation required for attendees) or locally in **VS Code**. Every `___` code-along exercise is immediately followed by a collapsible/runnable **Fallback Solution** cell so nobody falls behind.

| Part | Time | Notebook | Core Method | Open in Colab |
| :--- | :--- | :--- | :--- | :---: |
| **Part 0** | 12:30–12:50 | [`00_corpus_cleaning_dfm.ipynb`](notebooks/00_corpus_cleaning_dfm.ipynb) | Light regex cleaning, `CountVectorizer`, DFM sparsity, KWIC, TF-IDF & cosine intuition | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/naeemamr/text-as-data-workshop/blob/main/notebooks/00_corpus_cleaning_dfm.ipynb) |
| **Part 1** | 12:50–13:15 | [`01_dictionary.ipynb`](notebooks/01_dictionary.ipynb) | Deductive keyword dictionary, hits per 100 words, precision/recall/F1 & KWIC error audit | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/naeemamr/text-as-data-workshop/blob/main/notebooks/01_dictionary.ipynb) |
| **Part 2** | 13:15–13:40 | [`02_supervised_classifier.ipynb`](notebooks/02_supervised_classifier.ipynb) | Penalised `LogisticRegression` (L2/ridge), train vs. gold split, class imbalance, top $\beta$ words | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/naeemamr/text-as-data-workshop/blob/main/notebooks/02_supervised_classifier.ipynb) |
| **Part 3** | 13:40–14:05 | [`03_topic_model_lda.ipynb`](notebooks/03_topic_model_lda.ipynb) | Unsupervised `LatentDirichletAllocation` ($k=10$), interpreting $\beta$ & $\theta$, thresholding topics | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/naeemamr/text-as-data-workshop/blob/main/notebooks/03_topic_model_lda.ipynb) |
| **Part 4** | 14:05–14:30 | [`04_zero_shot_llm_demo.ipynb`](notebooks/04_zero_shot_llm_demo.ipynb) | *Presenter Demo:* Structured zero-shot codebook prompting, evidence quotes, human-vs-LLM $\kappa$ | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/naeemamr/text-as-data-workshop/blob/main/notebooks/04_zero_shot_llm_demo.ipynb) |
| **Synthesis** | 14:30–15:00 | [`05_comparison_and_salary.ipynb`](notebooks/05_comparison_and_salary.ipynb) | *Presenter Synthesis:* Side-by-side F1 table & $\ln(\text{salary})$ OLS regression across all measures | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/naeemamr/text-as-data-workshop/blob/main/notebooks/05_comparison_and_salary.ipynb) |

---

## Repository Structure

```text
text-as-data-workshop/
├── notebooks/        # Self-contained workshop notebooks (00–05) and concept figures
├── data/             # Stratified ~3,000-posting sample, train/gold/LLM labels, and method predictions
├── prompts/          # Shared human + LLM codebook (codebook_prompt.md)
├── scripts/          # Maintainer scripts run locally in VS Code (sampling, batch LLM labelling, gold merge)
└── requirements.txt  # Python dependencies for local VS Code execution
```

---

## Running Locally in VS Code

1. Clone this repository and open the folder in **VS Code**:
   ```bash
   git clone https://github.com/naeemamr/text-as-data-workshop.git
   cd text-as-data-workshop
   ```
2. Create and activate a Python 3.10+ virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate        # macOS / Linux
   # .venv\Scripts\Activate.ps1     # Windows PowerShell
   ```
3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Open any `.ipynb` file in `notebooks/`, click **Select Kernel** (top-right of the editor), and choose **Python Environments -> `.venv`**.

---

## Acknowledgements

Parts of the workshop design and pedagogical framing draw inspiration, with permission, from Martijn Schoonvelde's Essex Summer School 2026 course [*Introduction to Quantitative Text Analysis*](https://github.com/hjmschoonvelde/ess_qta_2026), which builds on lab materials by Stefan Müller.
