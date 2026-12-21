from pathlib import Path
import joblib
import numpy as np
from PIL import Image
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from pytorch_tabnet.pretraining import TabNetPretrainer
from pytorch_tabnet.tab_model import TabNetClassifier
from data import KELAS
from fitur import fitur

def muat(split):
    X, y = [], []
    for i, kelas in enumerate(KELAS):
        for f in sorted(Path("dataset", split, kelas).iterdir()):
            with Image.open(f) as img:
                X.append(fitur(img))
            y.append(i)
    return np.array(X), np.array(y)

x_train, y_train = muat("train")
x_val, y_val = muat("val")
x_test, y_test = muat("test")

scaler = StandardScaler().fit(x_train)
x_train, x_val, x_test = (scaler.transform(x).astype("float32") for x in (x_train, x_val, x_test))

ann = MLPClassifier((64, 32), early_stopping=True, max_iter=200, random_state=42)
ann.fit(x_train, y_train)
print("ANN tabular")
print(classification_report(y_test, ann.predict(x_test), target_names=KELAS, zero_division=0))

pre = TabNetPretrainer(seed=42)
pre.fit(x_train, eval_set=[x_val], max_epochs=30, patience=8)
tabnet = TabNetClassifier(seed=42)
tabnet.fit(x_train, y_train, eval_set=[(x_val, y_val)], eval_metric=["accuracy"],
           max_epochs=60, patience=10, from_unsupervised=pre)
print("TabNet")
print(classification_report(y_test, tabnet.predict(x_test), target_names=KELAS, zero_division=0))

joblib.dump({"scaler": scaler, "ann": ann, "tabnet": tabnet}, "models/tabular.pkl")