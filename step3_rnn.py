"""Model 2: Vanilla RNN (reads the words one by one, in order)."""
from tensorflow.keras import layers, models

from common import EMBED_DIM, VOCAB_SIZE, train_and_evaluate

model = models.Sequential([
    layers.Input(shape=(200,)),
    layers.Embedding(VOCAB_SIZE, EMBED_DIM, mask_zero=True),
    layers.SimpleRNN(64),
    layers.Dropout(0.3),
    layers.Dense(32, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(1, activation="sigmoid"),
])

train_and_evaluate(model, "vanilla_rnn")