"""Settings and functions shared by ALL models (keeps the comparison fair)."""
import json
import os

import matplotlib
matplotlib.use("Agg")          # save graphs to files, no pop-up window
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

SEED = 42
VOCAB_SIZE = 10000
EMBED_DIM = 64
BATCH_SIZE = 128
MAX_EPOCHS = 12
LEARNING_RATE = 0.001
CLIP_NORM = 1.0                # gradient clipping threshold

tf.keras.utils.set_random_seed(SEED)


def train_and_evaluate(model, name):
    data = np.load("data/processed.npz")
    for folder in ["models", "results"]:
        os.makedirs(folder, exist_ok=True)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(LEARNING_RATE,
                                           global_clipnorm=CLIP_NORM),
        loss="binary_crossentropy",
        metrics=["accuracy"])
    model.summary()

    callbacks = [
        # learning rate schedule: halve it when validation loss stops improving
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=1, verbose=1),
        # stop early and keep the best weights
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True),
    ]
    history = model.fit(
        data["X_train"], data["y_train"],
        validation_data=(data["X_val"], data["y_val"]),
        epochs=MAX_EPOCHS, batch_size=BATCH_SIZE,
        callbacks=callbacks, verbose=2)

    # Test data is used only here, after training is finished
    probs = model.predict(data["X_test"], batch_size=256, verbose=0).ravel()
    preds = (probs >= 0.5).astype(int)
    y = data["y_test"]
    matrix = confusion_matrix(y, preds)
    print("\nTest accuracy:", f"{(preds == y).mean() * 100:.2f}%")
    print("Confusion matrix [rows = actual, columns = predicted]:")
    print(matrix)
    print(classification_report(y, preds, digits=4,
                                target_names=["negative", "positive"]))

    # Save everything for later comparison and error analysis
    model.save(f"models/{name}.keras")
    np.save(f"results/{name}_probs.npy", probs)
    with open(f"results/{name}_history.json", "w") as f:
        json.dump({k: [float(v) for v in vals]
                   for k, vals in history.history.items()}, f)

    plt.figure(figsize=(10, 4))
    for i, metric in enumerate(["accuracy", "loss"], start=1):
        plt.subplot(1, 2, i)
        plt.plot(history.history[metric], marker="o", label="train")
        plt.plot(history.history["val_" + metric], marker="o", label="validation")
        plt.title(f"{name}: {metric}")
        plt.xlabel("epoch (starting at 0)")
        plt.legend()
    plt.tight_layout()
    plt.savefig(f"results/{name}_curves.png", dpi=150)
    print(f"Saved model, history and graph for '{name}'.")