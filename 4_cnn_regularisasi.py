import tensorflow as tf
from tensorflow.keras import layers, regularizers
from data import *

tf.keras.utils.set_random_seed(42)
train, _ = muat("train", augmentasi=True, acak=True)
val, _ = muat("val")

model = tf.keras.Sequential([tf.keras.Input((IMG, IMG, 3)), layers.Rescaling(1/255)])
for filter in (32, 64, 128, 128):
    model.add(layers.Conv2D(filter, 3, padding="same", use_bias=False))
    model.add(layers.BatchNormalization())
    model.add(layers.ReLU())
    model.add(layers.MaxPooling2D())
model.add(layers.GlobalAveragePooling2D())
model.add(layers.Dropout(0.4))
model.add(layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4)))
model.add(layers.Dense(9, activation="softmax"))

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5),
]
h = model.fit(train, validation_data=val, epochs=30, callbacks=callbacks)

model.save("models/cnn_regularisasi.keras")
evaluasi("cnn_regularisasi", model, h.history)