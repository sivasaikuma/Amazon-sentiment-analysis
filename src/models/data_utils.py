import pandas as pd
import re
import os
from sklearn.model_selection import train_test_split

def clean_text(text):
    """Basic text cleaning, ensures string input"""
    text = str(text).lower()  # convert to string & lowercase
    text = re.sub(r"<.*?>", " ", text)  # remove HTML tags
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)  # remove special chars
    text = re.sub(r"\s+", " ", text).strip()  # remove extra spaces
    return text

def process_dataframe(df):
    """Combine title + content, clean text, drop missing labels"""
    df = df.dropna(subset=["label"])  # drop rows with missing labels
    df["title"] = df["title"].fillna("")
    df["content"] = df["content"].fillna("")
    df["text"] = (df["title"] + " " + df["content"]).apply(clean_text)
    return df[["label", "text"]]

def save_dataframe(df, output_path):
    """Save dataframe to CSV"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"✅ Saved: {output_path} ({len(df)} rows)")

def prepare_datasets(train_path, test_path, output_dir, val_size=0.2, random_state=42):
    # Load raw data
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # Clean
    train_df = process_dataframe(train_df)
    test_df = process_dataframe(test_df)

    # Split train into train + val
    train_split, val_split = train_test_split(
        train_df, test_size=val_size, random_state=random_state, stratify=train_df["label"]
    )

    # Save
    save_dataframe(train_split, os.path.join(output_dir, "train_processed.csv"))
    save_dataframe(val_split, os.path.join(output_dir, "val_processed.csv"))
    save_dataframe(test_df, os.path.join(output_dir, "test_processed.csv"))

if __name__ == "__main__":
    prepare_datasets(
        train_path="data/raw/train.csv",
        test_path="data/raw/test.csv",
        output_dir="data/processed"
    )
