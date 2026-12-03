# Amazon Sentiment Analysis using NLP and BERT

## Project Overview

This project focuses on analyzing customer reviews from Amazon and classifying their sentiment using Natural Language Processing (NLP) and Machine Learning techniques.

The project explores traditional machine learning approaches using TF-IDF features and transformer-based models for text classification. It includes data preprocessing, exploratory data analysis, model training, evaluation, and performance visualization.

## Objectives

- Analyze customer review text and identify sentiment patterns.
- Perform text cleaning and preprocessing.
- Implement TF-IDF-based machine learning baselines.
- Fine-tune a BERT-based transformer model for sentiment classification.
- Evaluate model performance using standard classification metrics.
- Visualize model performance using confusion matrices.

## Technologies Used

- **Programming Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **NLP:** Hugging Face Transformers
- **Deep Learning:** PyTorch
- **Visualization:** Matplotlib, Seaborn, WordCloud
- **Configuration:** YAML
- **Development:** Jupyter Notebook

## Project Structure

```text
amazon-sentiment/
│
├── configs/
│   ├── tfidf.yaml
│   └── transformer.yaml
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_tfidf_baselines.ipynb
│   └── 03_transformer_finetune.ipynb
│
├── src/
│   ├── models/
│   │   ├── data_utils.py
│   │   └── train_transformer.py
│   └── evaluate.py
│
├── models/
│   ├── logistic_regression.pkl
│   ├── naive_bayes.pkl
│   └── svm.pkl
│
├── results/
│   ├── confusion_matrix.png
│   ├── eval_results.csv
│   └── eval_results.json
│
├── requirements.txt
└── README.md
