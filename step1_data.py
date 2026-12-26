import json
import os
import re
import urllib.request
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import pad_sequences

URL = ("https://raw.githubusercontent.com/Ankit152/"
       "IMDB-sentiment-analysis/master/IMDB-Dataset.csv")
VOCAB_SIZE = 10000   # number of word IDs we keep
MAX_LEN = 200        # every review becomes exactly 200 IDs
SEED = 42

# 1. Download (only the first time) and load
os.makedirs("data", exist_ok=True)
path = "data/IMDB-Dataset.csv"
if not os.path.exists(path):
    print("Downloading dataset...")
    urllib.request.urlretrieve(URL, path)
df = pd.read_csv(path)
print("Loaded:", df.shape)


# 2. Clean the text
def clean(text):
    text = text.lower()
    text = re.sub(r"<br\s*/?>", " ", text)     # remove HTML line breaks
    text = re.sub(r"[^a-z' ]", " ", text)      # keep letters and apostrophes
    return " ".join(text.split())              # remove extra spaces


print("Missing values:", int(df.isnull().sum().sum()))
df = df.dropna()
df["review"] = df["review"].apply(clean)
df["label"] = df["sentiment"].map({"negative": 0, "positive": 1})

# 3. Remove duplicates BEFORE splitting
before = len(df)
df = df.drop_duplicates(subset="review")
print("Duplicates removed:", before - len(df))

# 4. Stratified split: 70% train, 15% validation, 15% test
train_df, temp_df = train_test_split(
    df, test_size=0.30, stratify=df["label"], random_state=SEED)
val_df, test_df = train_test_split(
    temp_df, test_size=0.50, stratify=temp_df["label"], random_state=SEED)

lengths = train_df["review"].str.split().str.len()
print("Training review length (words): median", int(lengths.median()),
      "| average", round(lengths.mean()), "| longest", lengths.max())
print("Training reviews longer than MAX_LEN:",
      f"{(lengths > MAX_LEN).mean() * 100:.1f}%")

# 5. Build the vocabulary from TRAINING data only
counts = Counter(word for text in train_df["review"] for word in text.split())
# ID 0 = padding, ID 1 = unknown word
vocab = {word: i + 2
         for i, (word, _) in enumerate(counts.most_common(VOCAB_SIZE - 2))}


# 6. Words -> IDs, then padding / truncation
def encode(texts):
    ids = [[vocab.get(word, 1) for word in text.split()] for text in texts]
    return pad_sequences(ids, maxlen=MAX_LEN, padding="pre", truncating="pre")


arrays = {}
for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
    arrays["X_" + name] = encode(part["review"])
    arrays["y_" + name] = part["label"].to_numpy()
    # original lengths are needed later for sequence length analysis
    arrays["len_" + name] = part["review"].str.split().str.len().to_numpy()
    print(f"{name:5s} X={arrays['X_' + name].shape} "
          f"positive={part['label'].mean() * 100:.1f}%")

# 7. Save for the next step
np.savez_compressed("data/processed.npz", **arrays)
with open("data/vocab.json", "w") as f:
    json.dump(vocab, f)
test_df[["review", "label"]].to_csv("data/test_reviews.csv", index=False)
print("Saved processed data in the data folder.")