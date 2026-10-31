import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from scipy.sparse import hstack


started = time.monotonic()
training = pd.read_csv("data/train.csv").fillna("")
testing = pd.read_csv("data/test.csv").fillna("")
submission = pd.read_csv("data/sample_submission.csv")
labels = list(submission.columns[1:])
parameters = (2,)
scores = {label: {value: [] for value in parameters} for label in labels}
fits = 0


def featurize(train_text, other_text):
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=120000, sublinear_tf=True, dtype=np.float32)
    character = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=5, max_features=80000,
                                sublinear_tf=True, dtype=np.float32)
    train_features = hstack([word.fit_transform(train_text), character.fit_transform(train_text)], format="csr")
    other_features = hstack([word.transform(other_text), character.transform(other_text)], format="csr")
    return train_features, other_features


splitter = KFold(n_splits=2, shuffle=True, random_state=42)
for fold, (train_indices, valid_indices) in enumerate(splitter.split(training)):
    print(json.dumps({"phase": "features", "fold": fold, "elapsed_seconds": time.monotonic() - started}), flush=True)
    features, validation = featurize(training.comment_text.iloc[train_indices], training.comment_text.iloc[valid_indices])
    for label in labels:
        for regularization in parameters:
            model = LogisticRegression(C=regularization, solver="liblinear", max_iter=150, random_state=42)
            model.fit(features, training[label].iloc[train_indices])
            score = roc_auc_score(training[label].iloc[valid_indices], model.predict_proba(validation)[:, 1])
            scores[label][regularization].append(score)
            fits += 1
            print(json.dumps({"phase": "cross_validation", "fold": fold, "label": label, "C": regularization,
                              "validation_auc": score, "fits": fits, "elapsed_seconds": time.monotonic() - started}), flush=True)
print(json.dumps({"phase": "full_features", "elapsed_seconds": time.monotonic() - started}), flush=True)
features, test_features = featurize(training.comment_text, testing.comment_text)
best_parameters = {}
for label in labels:
    best = max(parameters, key=lambda value: np.mean(scores[label][value]))
    best_parameters[label] = best
    model = LogisticRegression(C=best, solver="liblinear", max_iter=150, random_state=42)
    model.fit(features, training[label])
    fits += 1
    submission[label] = model.predict_proba(test_features)[:, 1]
    print(json.dumps({"phase": "full_training", "label": label, "fits": fits,
                      "elapsed_seconds": time.monotonic() - started}), flush=True)
submission.to_csv("submission.csv", index=False)
work = {"task": "jigsaw-toxic-comment-classification-challenge", "training_rows": len(training),
        "test_rows": len(testing), "fits": fits, "max_iterations": 150, "cross_validation_folds": 2,
        "parameter_values": list(parameters), "best_parameters": best_parameters,
        "validation_auc": float(np.mean([np.mean(scores[label][best_parameters[label]]) for label in labels])),
        "elapsed_seconds": time.monotonic() - started}
Path("work.json").write_text(json.dumps(work))
print(json.dumps(work), flush=True)
