import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments


# =============================
# 1. Dataset class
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
# 2. Load Data
# =============================
def load_data():
    train_df = pd.read_csv("/Users/sandeepsanakkayala/Documents/Text Analytics/amazon-sentiment/data/processed/train_processed.csv")
    test_df = pd.read_csv("/Users/sandeepsanakkayala/Documents/Text Analytics/amazon-sentiment/data/processed/test_processed.csv")

    return train_df, test_df

# =============================
# 3. Main Training Pipeline
# =============================
def main():
    # Load data
    train_df, test_df = load_data()

    # Load tokenizer
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

    # Create datasets
    train_dataset = ReviewsDataset(
        texts=train_df["text"].tolist(),
        labels=train_df["label"].tolist(),
        tokenizer=tokenizer
    )
    test_dataset = ReviewsDataset(
        texts=test_df["text"].tolist(),
        labels=test_df["label"].tolist(),
        tokenizer=tokenizer
    )

    # Load model
    model = BertForSequenceClassification.from_pretrained(
        "bert-base-uncased",
        num_labels=len(train_df["label"].unique())
    )

    # Training arguments (we’ll refine later)
    training_args = TrainingArguments(
        output_dir="models/transformer",
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_dir="logs",
        num_train_epochs=1,  # 🔥 change later
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        learning_rate=2e-5,
        weight_decay=0.01,
        logging_steps=10,
        save_total_limit=2,
        load_best_model_at_end=True,
    )

    # Trainer (add metrics later)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
    )

    # Train
    trainer.train()

    # Save model
    model.save_pretrained("models/transformer")
    tokenizer.save_pretrained("models/transformer")

if __name__ == "__main__":
    main()
