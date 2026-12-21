import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from sklearn.metrics import classification_report
from data import KELAS
from teks import data

tf.keras.utils.set_random_seed(42)
x_train, y_train = data(slice(0, 5))
x_val, y_val = data(slice(5, 6))
x_test, y_test = data(slice(6, 8))

vec = layers.TextVectorization(output_sequence_length=10, standardize=None)
vec.adapt(np.array(x_train))
angka = lambda x: vec(np.array(x)).numpy()

model = tf.keras.Sequential([
    tf.keras.Input((10,)),
    layers.Embedding(vec.vocabulary_size(), 32, mask_zero=True),
    layers.Bidirectional(layers.LSTM(32)),
    layers.Dropout(0.3),
    layers.Dense(9, activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(angka(x_train), y_train, validation_data=(angka(x_val), y_val),
          epochs=20, batch_size=16)

pred = model.predict(angka(x_test)).argmax(axis=1)
print(classification_report(y_test, pred, target_names=KELAS, zero_division=0))

model.save("models/rnn.keras")
with open("models/vocab.json", "w") as f:
    json.dump(vec.get_vocabulary(), f)