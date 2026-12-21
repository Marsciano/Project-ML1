import tensorflow as tf
from tensorflow.keras import layers
from data import *

tf.keras.utils.set_random_seed(42)
train, _ = muat("train", augmentasi=False, acak=True)
val, _ = muat("val")

model = tf.keras.Sequential([
    tf.keras.Input((IMG, IMG, 3)),
    layers.Rescaling(1/255),
    layers.Conv2D(16, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dense(9, activation="softmax"),
])
model.summary()
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
h = model.fit(train, validation_data=val, epochs=15)

model.save("models/cnn.keras")
evaluasi("cnn", model, h.history)