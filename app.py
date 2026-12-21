import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image
from sentence_transformers import SentenceTransformer
from data import KELAS, IMG
from teks import bersihkan

st.set_page_config(page_title="Klasifikasi Sampah", layout="wide")

@st.cache_resource
def model_gambar(nama):
    return tf.keras.models.load_model(f"models/{nama}.keras")

@st.cache_resource
def model_teks():
    with open("models/vocab.json") as f:
        vocab = json.load(f)
    vec = tf.keras.layers.TextVectorization(
        output_sequence_length=10, standardize=None, vocabulary=vocab)
    return (vec, tf.keras.models.load_model("models/rnn.keras"),
            SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2"),
            joblib.load("models/teks_transfer.pkl"))

def tampil(judul, p):
    i = int(np.argmax(p))
    st.subheader(f"{judul}: {KELAS[i]} ({p[i]:.1%})")
    st.bar_chart(pd.Series(p, index=KELAS))

st.title("♻️ Klasifikasi Sampah")
ada_tabular = Path("models/tabular.pkl").exists()
tabs = st.tabs(["Gambar", "Teks", "Evaluasi"] + (["Tabular"] if ada_tabular else []))

with tabs[0]:
    nama = st.selectbox("Model", ["finetune", "transfer", "cnn_regularisasi", "cnn", "ann"])
    file = st.file_uploader("Unggah foto sampah", type=["jpg", "jpeg", "png"])
    if file:
        img = Image.open(file).convert("RGB")
        st.image(img, width=300)
        x = tf.image.resize(np.array(img), (IMG, IMG))[None]
        tampil(nama, model_gambar(nama).predict(x)[0])

with tabs[1]:
    teks = st.text_input("Deskripsikan sampahnya", "saya membuang botol plastik")
    if teks:
        vec, rnn, encoder, clf = model_teks()
        bersih = bersihkan(teks)
        tampil("RNN", rnn.predict(vec(np.array([bersih])))[0])
        tampil("Transfer learning", clf.predict_proba(encoder.encode([bersih]))[0])

with tabs[2]:
    for gambar in sorted(Path("reports").glob("*.png")):
        st.image(str(gambar), caption=gambar.stem)

if ada_tabular:
    from fitur import fitur
    with tabs[3]:
        if file:
            tab = joblib.load("models/tabular.pkl")
            z = tab["scaler"].transform([fitur(img)]).astype("float32")
            tampil("ANN tabular", tab["ann"].predict_proba(z)[0])
            tampil("TabNet", tab["tabnet"].predict_proba(z)[0])
        else:
            st.info("Unggah gambar di tab Gambar dulu.")