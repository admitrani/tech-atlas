"""Portable form of the first-stage filter in atlas/wikifull.py.

The original trained the filter from curated labels and set a score cutoff on
a random reference sample. The same estimator/configuration is used here
with caller-supplied, in-memory records rather than the private SQLite store.
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import numpy as np


def train_filter(training, reference, keep_share=0.20):
    if not 0 < keep_share < 1:
        raise ValueError("keep_share must be between 0 and 1")
    tf = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2,
                         max_features=200_000)
    model = LogisticRegression(C=2, max_iter=4000, class_weight="balanced")
    model.fit(tf.fit_transform([f"{t} {l}" for t, l, _ in training]),
              [d != "no" for _, _, d in training])
    def predict(rows):
        return model.predict_proba(tf.transform([f"{t} {l}" for t, l in rows]))[:, 1]
    threshold = float(np.quantile(predict(reference), 1 - keep_share))
    return predict, threshold


def route_candidates(records, predict, threshold):
    """First-pass selection from portable records; retain lead only for candidates."""
    rows = list(records)
    if not rows:
        return []
    scores = predict([(title, lead) for _, title, lead in rows])
    return [(cid, title, float(score), bool(score >= threshold),
             lead if score >= threshold else None)
            for (cid, title, lead), score in zip(rows, scores)]
