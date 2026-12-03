# Amazon Reviews Sentiment Analysis

## Overview
This project predicts sentiment (positive/negative) from Amazon review text using both classical ML (TF-IDF + Logistic Regression) and Transformers (DistilBERT fine-tuning).

## Structure
- `data/` — raw & processed data
- `notebooks/` — EDA, baselines, and transformer fine-tuning
- `src/` — reusable scripts and modules
- `reports/` — figures & tables
- `configs/` — YAML configs for experiments

## How to Run
1. Install requirements: `pip install -r requirements.txt`
2. Run EDA: `jupyter notebook notebooks/01_eda.ipynb`
3. Train TF-IDF model: `python src/train_tfidf.py`
4. Train Transformer: `python src/train_transformer.py`
