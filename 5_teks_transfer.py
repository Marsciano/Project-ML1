import joblib
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from data import KELAS
from teks import data

x_train, y_train = data(slice(0, 5))
x_test, y_test = data(slice(6, 8))

encoder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
clf = LogisticRegression(max_iter=2000)
clf.fit(encoder.encode(x_train), y_train)

pred = clf.predict(encoder.encode(x_test))
print(classification_report(y_test, pred, target_names=KELAS, zero_division=0))

joblib.dump(clf, "models/teks_transfer.pkl")