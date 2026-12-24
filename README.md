# Confidence-weighted learning for noisy, drifting CFPB debt collection complaints

Final-year research project, [YOUR NAME], [UNIVERSITY], 2026.

**Question.** Consumer-selected issue labels in CFPB debt collection complaints are noisy and the language and category mix change over time.
Can (1) confidence-weighted training and (2) temporal domain regularisation make a complaint classifier more robust?
Train on 2024 complaints, test on held-out 2025 complaints, with injected label noise at 0 / 5 / 10 / 20%.

## Main findings (Macro-F1 on 2025 test, mean ± std over 5 seeds)

| Model | 0% noise | 20% noise |
|---|---|---|
| A TF-IDF + Logistic Regression | 0.425 | 0.383 ± 0.004 |
| B MiniLM + cross-entropy | 0.414 ± 0.004 | 0.392 ± 0.005 |
| C B + label smoothing | 0.410 ± 0.005 | 0.389 ± 0.007 |
| **D B + class-normalised confidence weights** | **0.434 ± 0.003** | **0.425 ± 0.003** |
| E B + temporal (domain-adversarial) regularisation | 0.413 ± 0.006 | 0.389 ± 0.013 |
| F D + E | 0.432 ± 0.002 | 0.426 ± 0.004 |

- Confidence weighting (D) beats plain cross-entropy at every noise level (+0.021 to +0.033, 5/5 seeds), and a shuffled-weights control shows the gain comes from the confidence information. With class-conditional 20% noise: D 0.416 vs B 0.380.
- Gains are largest for the most ambiguous (lowest-confidence) categories.
- Temporal regularisation on frozen MiniLM features gave no benefit; combining it with D adds nothing.
- D's raw probabilities are over-confident (ECE 0.20); one-parameter temperature scaling fitted on 2024 data reduces ECE to 0.03 on 2025.
- Limitations: frozen encoder, synthetic injected noise, one dataset and one train/test period, small absolute performance (labels overlap heavily).

Full tables: `results/`. Figures: `figures/`.

## Repository layout
```
notebooks/   01 cleaning, 02 EDA, 02b splits, 03 baselines, 04/04b confidence weighting,
             05 temporal regularisation, 06 final evaluation, 07 export final model
src/         cfpb_utils.py   shared training / evaluation code
app/         Streamlit demo (app.py, inference.py, model/)
results/     result tables (csv)
figures/     figures (png)
data/        not included, see data/README.md
```

## Reproduce
1. Get the data (see `data/README.md`) and place the prepared CSV in `data/raw/`.
2. `pip install -r requirements.txt`
3. Run the notebooks in order 01 -> 07. Notebooks 03 to 07 need a GPU for reasonable speed (Colab T4 works). The notebooks mount Google Drive and expect the project in `MyDrive/CFPB_Research`; change `BASE` in the first code cell to run elsewhere.
4. Seeds are fixed (42 to 46).

## Demo app
```
cd app
pip install -r requirements.txt
streamlit run app.py
```
Research prototype only. Not for legal or compliance decisions. Do not enter personal information.

## Data and licence
Data: CFPB Consumer Complaint Database (public). Not redistributed here. Code: MIT (see LICENSE).
