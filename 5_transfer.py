import tensorflow as tf
from tensorflow.keras import layers
from data import *

tf.keras.utils.set_random_seed(42)
train, _ = muat("train", acak=True)
val, _ = muat("val")

dasar = tf.keras.applications.MobileNetV2(
    input_shape=(IMG, IMG, 3), include_top=False, weights="imagenet")
dasar.trainable = False

inputs = tf.keras.Input((IMG, IMG, 3))
x = layers.Rescaling(1/127.5, offset=-1)(inputs)
x = dasar(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(9, activation="softmax")(x)
model = tf.keras.Model(inputs, outputs)

stop = tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)

# Tahap 1: latih lapisan klasifikasi saja
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
h = model.fit(train, validation_data=val, epochs=15, callbacks=[stop])
model.save("models/transfer.keras")
evaluasi("transfer", model, h.history)

# Tahap 2: fine-tuning 30 lapisan terakhir
dasar.trainable = True
for layer in dasar.layers[:-30]:
    layer.trainable = False
model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
h = model.fit(train, validation_data=val, epochs=10, callbacks=[stop])
model.save("models/finetune.keras")
evaluasi("finetune", model, h.history)