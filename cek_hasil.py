from pathlib import Path
import tensorflow as tf
from data import muat

test, _ = muat("test")
for file in sorted(Path("models").glob("*.keras")):
    if file.stem == "rnn":          # rnn untuk teks, bukan gambar
        continue
    model = tf.keras.models.load_model(file)
    loss, acc = model.evaluate(test, verbose=0)
    print(f"{file.stem:20s} akurasi test: {acc:.2%}   loss: {loss:.3f}")