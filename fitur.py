import numpy as np

def fitur(img):
    a = np.asarray(img.convert("RGB").resize((128, 128)), dtype="float32") / 255
    g = a.mean(axis=2)
    hist = np.histogram(g, bins=4, range=(0, 1))[0] / g.size
    tepi = np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean()
    return np.r_[a.mean((0, 1)), a.std((0, 1)), hist, tepi].astype("float32")