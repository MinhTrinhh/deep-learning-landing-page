# AI Usage Disclosure

**Course:** CO3133 — Deep Learning and Its Applications · Semester-261
**Group:** G-10
**Assignment:** Assignment 3 — Multimodal Deep Learning (N24News image–text news classification)

This file logs all generative AI tool usage for Assignment 3 (handbook Section 5.2 fields).
Every number, table and figure in the report and on the assignment page comes from code that was actually run
(EDA notebook locally, `02_colab_runner.ipynb` and `03_colab_m3.ipynb` on Google Colab); AI tools did not produce any result value.

---

## Detailed Log

```
Tool: Claude (Claude Code, Anthropic)
Used by: Trần Phước Sang
Time / stage: M1 Proposal (Nov 2026)
Task: Dataset proposal and EDA
Prompt summary: Asked for help writing the N24News dataset proposal and an EDA notebook covering pair validity, missing modalities, class distribution, text length, image statistics, and duplicate / leakage checks.
AI contribution: Drafted the proposal LaTeX and the notebook cells; suggested the duplicate-aware split (near-duplicate articles kept in one split).
Student verification: Ran the EDA notebook end to end on the real dataset; checked counts against nytimes.json and the N24News paper (Wang et al., 2022); edited the proposal text.
Affected files/sections: Assignment3/dataproposal/, Assignment3/notebook/01_eda_n24news.ipynb, Assignment3/outputs/eda/, report Part 1.
Responsible member: Trần Phước Sang
Verification sources: N24News paper and repository README; pandas outputs of the notebook.

Tool: Claude (Claude Code, Anthropic)
Used by: Trần Phước Sang
Time / stage: M2 Draft (Nov 2026)
Task: Baseline pipeline (unimodal A, unimodal B, simple fusion), figures, page and report draft
Prompt summary: Asked for a frozen-feature pipeline (dataset loading, RoBERTa / ViT feature extraction, shared MLP head, training with early stopping on val macro-F1, evaluation, plots) and for the M2 sections of the page and report from the run outputs.
AI contribution: Drafted code and LaTeX/HTML text; suggested excluding CLIP from the image-only baseline (its vision tower reads rendered text) and the support / conflict analysis.
Student verification: Ran 02_colab_runner.ipynb on Colab; checked every reported number against outputs/metrics/m2; reviewed the code against the PyTorch and Hugging Face transformers documentation.
Affected files/sections: Assignment3/code/ (dataset, extract_features, models, train, evaluate, plot_m2), Assignment3/index.html, report Parts 2–3.
Responsible member: Trần Phước Sang
Verification sources: PyTorch docs, transformers docs (RobertaModel, ViTModel), scikit-learn docs (f1_score).

Tool: Claude Opus 5.5 (Claude Code, Anthropic)
Used by: Trần Phước Sang
Time / stage: M3 Final (2 Dec 2026)
Task: Improved multimodal model, ablations, M3 evaluation, final report / page / slides
Prompt summary: Asked for a status check against the handbook and a plan for M3, then for the improved model and the experiments that can run on the cached features within the deadline.
AI contribution: Implemented GatedFusion (per-dimension sigmoid gate, auxiliary unimodal heads, modality dropout) in models.py and train.py, the missing-modality evaluation, evaluate_m3.py (late fusion with weight chosen on val, grid, ablation, gate and support/conflict analysis, figures) and notebook 03_colab_m3.ipynb; tested the scripts on synthetic features before the real run; drafted the M3 text of the report, page and slides from the generated tables.
Student verification: Ran 03_colab_m3.ipynb on Colab on the real features; compared the re-trained baselines with the M2 numbers; checked every M3 number in the report and page against outputs/metrics/m3; reviewed the model code (gate, loss, modality-dropout mask).
Affected files/sections: Assignment3/code/models.py, train.py, evaluate.py, evaluate_m3.py, config.py, Assignment3/notebook/03_colab_m3.ipynb, Assignment3/outputs/metrics/m3/, Assignment3/index.html, report Parts 2–3, slides.
Responsible member: Trần Phước Sang
Verification sources: PyTorch docs; Arevalo et al. (2017) gated multimodal units; Wang et al. (2022) N24News; the generated metrics.json files.
```

---

## Student Responsibility Acknowledgement

- [x] All members understand and can explain every part of the submission.
- [x] No unchecked AI-generated code or text was submitted as-is.
- [x] AI was not used to fabricate data, experimental results, citations, or references.
- [x] No experiments were claimed that were not actually run.
- [x] No private/restricted/credential-bearing data was pasted into AI tools.
- [x] All AI-assisted content was verified via source code, real runs, official docs, or scholarly sources.
