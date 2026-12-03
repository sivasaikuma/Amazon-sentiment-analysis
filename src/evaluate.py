# src/models/evaluate.py

import os
import json
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import BertTokenizer, BertForSequenceClassification, Trainer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt


# =============================
# Dataset (reuse same as training)
# =============================
class ReviewsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = int(self.labels[idx])

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "labels": torch.tensor(label, dtype=torch.long)
        }


# =============================
# Metrics for Trainer
# =============================
def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="weighted")
    acc = accuracy_score(labels, preds)
    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# =============================
# Main Evaluation
# =============================
def main():
    os.makedirs("results", exist_ok=True)

    # Load test data
    test_df = pd.read_csv("data/processed/test_processed.csv")

    # Load tokenizer + model
    model_dir = "models/transformer"
    tokenizer = BertTokenizer.from_pretrained(model_dir)
    model = BertForSequenceClassification.from_pretrained(model_dir)

    # Create dataset
    test_dataset = ReviewsDataset(
        texts=test_df["text"].tolist(),
        labels=test_df["label"].tolist(),
        tokenizer=tokenizer
    )

    # Initialize Trainer
    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    # Evaluate
    results = trainer.evaluate(test_dataset)
    print("📊 Evaluation Results:", results)

    # Save metrics to CSV + JSON
    pd.DataFrame([results]).to_csv("results/eval_results.csv", index=False)
    with open("results/eval_results.json", "w") as f:
        json.dump(results, f, indent=4)

    # Predictions
    predictions = trainer.predict(test_dataset)
    pred_labels = np.argmax(predictions.predictions, axis=1)

    # Save predictions with original text
    test_df["predicted"] = pred_labels
    test_df.to_csv("results/test_with_predictions.csv", index=False)

    # Confusion matrix
    cm = confusion_matrix(test_df["label"], pred_labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap="Blues", values_format="d")
    plt.title("Confusion Matrix")
    plt.savefig("results/confusion_matrix.png")
    plt.close()


if __name__ == "__main__":
    main()
