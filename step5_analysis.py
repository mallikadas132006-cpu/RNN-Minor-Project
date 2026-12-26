"""Sequence length, long-term memory, vanishing gradient and failure analysis.
Nothing is trained here; it studies the three saved models."""
import matplotlib
matplotlib.use("Agg")
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.utils import pad_sequences

names = ["baseline", "vanilla_rnn", "lstm"]
models = {n: tf.keras.models.load_model(f"models/{n}.keras") for n in names}
data = np.load("data/processed.npz")
X, y, lengths = data["X_test"], data["y_test"], data["len_test"]
with open("data/vocab.json") as f:
    vocab = json.load(f)


def encode(texts, keep=200):
    ids = [[vocab.get(w, 1) for w in t.split()][-keep:] for t in texts]
    return pad_sequences(ids, maxlen=200)


def predict(name, ids):
    return models[name].predict(ids, batch_size=256, verbose=0).ravel()


probs = {n: predict(n, X) for n in names}

# 1. Accuracy for different review lengths
print("\n1. ACCURACY BY ORIGINAL REVIEW LENGTH (words)")
groups = [("1-100", 1, 100), ("101-200", 101, 200),
          ("201-400", 201, 400), ("400+", 401, 100000)]
table = {}
for label, low, high in groups:
    m = (lengths >= low) & (lengths <= high)
    table[label] = {n: ((probs[n][m] >= 0.5) == y[m]).mean() * 100 for n in names}
    table[label]["reviews"] = int(m.sum())
table = pd.DataFrame(table).T
print(table.round(2))
table[names].plot(kind="bar", figsize=(8, 4), rot=0)
plt.ylim(60, 100)
plt.ylabel("test accuracy (%)")
plt.xlabel("review length (words)")
plt.tight_layout()
plt.savefig("results/length_accuracy.png", dpi=150)
plt.close()

# 2. Truncation ablation: models see only the last N words
print("\n2. ACCURACY WHEN ONLY THE LAST N WORDS ARE KEPT")
for keep in [25, 50, 100, 200]:
    cut = np.zeros_like(X)
    cut[:, -keep:] = X[:, -keep:]
    scores = [f"{n}={((predict(n, cut) >= 0.5) == y).mean() * 100:.2f}" for n in names]
    print(f"   N={keep:3d}: " + "  ".join(scores))

# 3. Long-term memory: an opinion followed by neutral filler words
print("\n3. LONG-TERM MEMORY TEST (probability of POSITIVE)")
filler = "the film is about a man and a woman in a town".split()
for opinion in ["this movie was excellent i loved it",
                "this movie was terrible i hated it"]:
    print("  ", opinion)
    for gap in [0, 25, 50, 100, 180]:
        extra = (filler * 20)[:gap]
        ids = encode([opinion + " " + " ".join(extra)])
        print(f"     {gap:3d} words later: " +
              "  ".join(f"{n}={predict(n, ids)[0]:.3f}" for n in names))

# 4. Word order test
print("\n4. WORD ORDER TEST (probability of POSITIVE)")
for text in ["not bad actually good", "not good actually bad"]:
    ids = encode([text])
    print(f"   {text}: " + "  ".join(f"{n}={predict(n, ids)[0]:.3f}" for n in names))

# 5. Vanishing gradient: how much does each word position affect the loss?
print("\n5. GRADIENT SIZE BY DISTANCE FROM THE LAST WORD")
sample = np.where(lengths >= 200)[0][:500]
ids = tf.constant(X[sample])
target = tf.constant(y[sample].reshape(-1, 1), dtype=tf.float32)
plt.figure(figsize=(8, 4))
for n in ["vanilla_rnn", "lstm"]:
    layers = models[n].layers
    with tf.GradientTape() as tape:
        vectors = layers[0](ids)
        tape.watch(vectors)
        out = vectors
        for layer in layers[1:]:
            out = layer(out, training=False)
        loss = tf.reduce_sum(tf.keras.losses.binary_crossentropy(target, out))
    grad = tape.gradient(loss, vectors)
    size = tf.norm(grad, axis=2).numpy().mean(axis=0)[::-1]   # 0 = last word
    for d in [0, 10, 50, 100, 199]:
        print(f"   {n:12s} distance {d:3d}: {size[d]:.2e}  "
              f"(relative to last word: {size[d] / size[0]:.4f})")
    plt.plot(size / size[0], label=n)
plt.yscale("log")
plt.xlabel("distance from last word")
plt.ylabel("gradient size (relative)")
plt.legend()
plt.tight_layout()
plt.savefig("results/vanishing_gradient.png", dpi=150)
plt.close()

# 6. Failure cases
print("\n6. FAILURE CASES")
reviews = pd.read_csv("data/test_reviews.csv")
p = probs["lstm"]
wrong = (p >= 0.5) != y
print("   LSTM wrong predictions:", int(wrong.sum()))
all_wrong = wrong.copy()
for n in ["baseline", "vanilla_rnn"]:
    all_wrong &= (probs[n] >= 0.5) != y
print("   Reviews that ALL three models got wrong:", int(all_wrong.sum()))
cases = reviews.assign(prob_positive=p)[wrong].copy()
cases["confidence_in_wrong_answer"] = (cases["prob_positive"] - 0.5).abs() + 0.5
cases = cases.sort_values("confidence_in_wrong_answer", ascending=False)
cases.to_csv("results/failure_cases.csv", index=False)
for _, row in pd.concat([cases[cases.label == 0].head(2),
                         cases[cases.label == 1].head(2)]).iterrows():
    actual = "positive" if row.label == 1 else "negative"
    print(f"\n   Actual {actual}, P(positive)={row.prob_positive:.3f}")
    print("   ..." + row.review[-300:])
print("\nSaved graphs and failure_cases.csv in the results folder.")