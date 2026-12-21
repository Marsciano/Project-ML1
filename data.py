from pathlib import Path
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

KELAS = ["Cardboard", "Food Organics", "Glass", "Metal", "Miscellaneous Trash",
         "Paper", "Plastic", "Textile Trash", "Vegetation"]
IMG = 128
Path("models").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)

def muat(split, augmentasi=True, acak=False):
    files, label = [], []
    for i, kelas in enumerate(KELAS):
        for f in sorted(Path("dataset", split, kelas).iterdir()):
            if augmentasi or not f.name.startswith("aug_"):
                files.append(str(f))
                label.append(i)

    def baca(f, y):
        x = tf.io.decode_image(tf.io.read_file(f), channels=3, expand_animations=False)
        return tf.image.resize(x, (IMG, IMG)), y

    ds = tf.data.Dataset.from_tensor_slices((files, label))
    if acak:
        ds = ds.shuffle(len(files), seed=42)
    return ds.map(baca).batch(32).prefetch(tf.data.AUTOTUNE), label

def evaluasi(nama, model, history):
    test, y = muat("test")
    pred = model.predict(test).argmax(axis=1)
    print(classification_report(y, pred, target_names=KELAS, zero_division=0))

    for i, k in enumerate(["accuracy", "loss"]):
        plt.subplot(1, 2, i + 1)
        plt.plot(history[k], label="train")
        plt.plot(history["val_" + k], label="val")
        plt.title(k)
        plt.legend()
    plt.tight_layout()
    plt.savefig(f"reports/{nama}_grafik.png")
    plt.close("all")

    ConfusionMatrixDisplay.from_predictions(y, pred, display_labels=KELAS, xticks_rotation=90)
    plt.tight_layout()
    plt.savefig(f"reports/{nama}_cm.png")
    plt.close("all")