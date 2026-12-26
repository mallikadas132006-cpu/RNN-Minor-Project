"""Model 1: non-recurrent baseline (average of word vectors)."""
from tensorflow.keras import layers, models

from common import EMBED_DIM, VOCAB_SIZE, train_and_evaluate

model = models.Sequential([
    layers.Input(shape=(200,)),
    layers.Embedding(VOCAB_SIZE, EMBED_DIM, mask_zero=True),
    layers.GlobalAveragePooling1D(),
    layers.Dropout(0.3),
    layers.Dense(32, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(1, activation="sigmoid"),
])

train_and_evaluate(model, "baseline")