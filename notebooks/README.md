# Workshop Notebooks (`notebooks/`)

This directory holds the six lab notebooks (`00` through `05`) and any static concept diagrams (`figures/`) embedded via relative/raw GitHub paths.

## Pedagogical & Engineering Standards

1. **Standalone Execution Contract:** Every notebook defines `DATA_URL` / `DATA_PATH` in one top configuration cell (loading from local `../data/` in VS Code if present, otherwise streaming from the public GitHub raw URL in Google Colab). Anyone opening `02` or `03` cold can run top-to-bottom without having run earlier notebooks.
2. **Preprocessing Matches the Representation:** Notebook `00` performs light structural cleaning only (HTML tags, URLs, whitespace normalisation) and deliberately preserves case, negation (`"no"`, `"not"`), and word forms so downstream notebooks (`01` regex dictionary, `02`/`03` bag-of-words `CountVectorizer`, `04` contextual LLM) each make and justify their own representation choices.
3. **Visible Helpers (No External `helpers.py`):** Short, commented definitions of `kwic()`, `score()`, and `top_words()` live directly in visible top cells of the notebooks that use them so learners see every line of code without fragile Colab file imports.
4. **Live Pacing Markers:**
   - `⏱️ In-session` marks cells executed live during the 20–25 minute slot.
   - `📖 Read later` marks deeper intuition checks, worked mathematical examples, "what stronger versions would do", and AI-assistant audit checkpoints for self-study after the workshop.
5. **Fill-in-the-Blank + Immediate Fallback:** Every `🧩 Your turn` cell containing `___` is followed immediately by a complete solution cell so live pacing never stalls.
6. **Identical Validation Ending:** Notebooks `01`–`04` end by calling `score()` on the held-out gold postings (`split == "gold"`), writing `predictions_<method>.csv`, and inspecting two concrete misclassified postings.
