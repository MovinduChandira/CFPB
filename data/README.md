# Data

The data are **not** stored in this repository (file size, and free-text complaints can still contain personal details).

Source: CFPB Consumer Complaint Database, https://www.consumerfinance.gov/data-research/consumer-complaints/
(public data published by the U.S. Consumer Financial Protection Bureau).

## What was used
Debt collection complaints received in 2024 and 2025 that include a consumer narrative.
Seven issue categories, one row per complaint ID.

Prepared file expected by notebook 01:
`data/raw/CFPB_Debt_Collection_ML_READY_2024_2025.csv`
Columns used: `complaint_id`, `date_received`, `issue`, `consumer_complaint_narrative` (plus `company` for EDA).

[Describe here exactly how this file was produced from the CFPB download: product filter, date range,
removal of empty narratives, deduplication by complaint ID. Copy the steps from your data README.]

## Rebuilding the processed files
Run the notebooks in order (see the main README). Notebook 01 and 02b create everything in `data/processed/`:
`complaints_clean.csv`, `train_2024.csv`, `adapt_2025_unlabeled.csv`, `test_2025.csv`, `split_manifest.csv`.
Notebook 03 creates the cached MiniLM embeddings (`emb_minilm_*.npy`).

Do not publish raw narratives or any file that contains them.
