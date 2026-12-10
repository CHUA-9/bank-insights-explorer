"""Scores new complaint text against the 13 NMF topics from the Task B notebook.

The cleaning rules, TF-IDF weights and topic matrix are the ones learned in the
Task B notebook, saved as plain arrays so the app does not depend on a pickled model.
"""
import json
import re
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).parent / "data"


class TopicModel:
    def __init__(self, data_dir=DATA_DIR):
        settings = json.loads((data_dir / "text_settings.json").read_text(encoding="utf-8"))
        self.stop_words = set(settings["stop_words"])
        self.lemmas = settings["lemmas"]
        self.labels = {int(k): v for k, v in settings["topic_labels"].items()}
        self.min_words = settings["min_words"]

        arrays = np.load(data_dir / "text_model.npz")
        self.terms = arrays["terms"]
        self.idf = arrays["idf"]
        self.H = arrays["H"]
        self.term_index = {t: i for i, t in enumerate(self.terms)}
        self.gram = self.H @ self.H.T

    def clean(self, text):
        text = text.lower()
        text = re.sub(r"\{\$[\d,\.]+\}", " ", text)
        text = re.sub(r"x{2,}", " ", text)
        text = re.sub(r"http\S+|www\.\S+", " ", text)
        text = re.sub(r"[^a-z\s]", " ", text)
        tokens = [w for w in text.split() if len(w) > 2 and w not in self.stop_words]
        tokens = [self.lemmas.get(w, w) for w in tokens]
        return [w for w in tokens if w not in self.stop_words and len(w) > 2]

    def vectorize(self, tokens):
        """TF-IDF with single words and word pairs, sublinear counts and unit length."""
        grams = tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]
        counts = {}
        for g in grams:
            j = self.term_index.get(g)
            if j is not None:
                counts[j] = counts.get(j, 0) + 1
        x = np.zeros(len(self.terms))
        for j, c in counts.items():
            x[j] = (1 + np.log(c)) * self.idf[j]
        norm = np.linalg.norm(x)
        return x / norm if norm > 0 else x

    def topic_weights(self, x, max_iter=1000):
        """Non negative least squares for x = w H with H fixed (what NMF.transform solves)."""
        b = self.H @ x
        w = np.zeros(len(b))
        for _ in range(max_iter):
            change = 0.0
            for j in range(len(b)):
                new = max(0.0, w[j] - (self.gram[j] @ w - b[j]) / self.gram[j, j])
                change = max(change, abs(new - w[j]))
                w[j] = new
            if change < 1e-10:
                break
        return w

    def score(self, text):
        tokens = self.clean(text)
        x = self.vectorize(tokens)
        w = self.topic_weights(x)
        shares = w / w.sum() if w.sum() > 0 else w
        return tokens, x, w, shares

    def top_terms_for(self, x, topic, n=8):
        """Terms in the text that push it most towards one topic."""
        contrib = x * self.H[topic - 1]
        idx = np.argsort(contrib)[::-1][:n]
        return [(self.terms[i], contrib[i]) for i in idx if contrib[i] > 0]
