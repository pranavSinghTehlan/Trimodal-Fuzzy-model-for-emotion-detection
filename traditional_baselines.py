"""Traditional machine-learning baselines on exactly the same train/test split as the deep models.

Features (no deep learning):
  Speech: mean and standard deviation of each of the 64 features over time (128 values)
  EEG:    the 2,548 ready-made features, reduced with PCA fitted on the training set
  Face:   48x48 pixels, reduced with PCA fitted on the training set

Models: Logistic Regression, Linear SVM, Random Forest, k-Nearest Neighbours.
Signal sets: EEG+Speech, EEG+Face, EEG+Speech+Face.
All scalers and PCA are fitted on the training split only. Test data is never used for fitting.

Output: results/traditional_baselines.json
"""

import json
import time
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.data.disjoint_data_loader import build_and_cache_strict_disjoint_dataset


def speech_stats(x):
    return np.concatenate([x.mean(axis=1), x.std(axis=1)], axis=1)


def main():
    d = build_and_cache_strict_disjoint_dataset()
    tr, te = d["train"], d["test"]
    y_tr, y_te = tr["labels"], te["labels"]

    sc = StandardScaler().fit(speech_stats(tr["speech"]))
    sp_tr, sp_te = sc.transform(speech_stats(tr["speech"])), sc.transform(speech_stats(te["speech"]))

    pca_e = PCA(n_components=64, random_state=42).fit(tr["eeg"])
    sc_e = StandardScaler().fit(pca_e.transform(tr["eeg"]))
    ee_tr, ee_te = sc_e.transform(pca_e.transform(tr["eeg"])), sc_e.transform(pca_e.transform(te["eeg"]))

    fl_tr, fl_te = tr["image"].reshape(len(y_tr), -1), te["image"].reshape(len(y_te), -1)
    pca_f = PCA(n_components=64, random_state=42).fit(fl_tr)
    sc_f = StandardScaler().fit(pca_f.transform(fl_tr))
    fa_tr, fa_te = sc_f.transform(pca_f.transform(fl_tr)), sc_f.transform(pca_f.transform(fl_te))

    sets = {
        "EEG+Speech": (np.hstack([sp_tr, ee_tr]), np.hstack([sp_te, ee_te])),
        "EEG+Face": (np.hstack([ee_tr, fa_tr]), np.hstack([ee_te, fa_te])),
        "EEG+Speech+Face": (np.hstack([sp_tr, ee_tr, fa_tr]), np.hstack([sp_te, ee_te, fa_te])),
    }
    models = {
        "Logistic Regression": lambda: LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
        "Linear SVM": lambda: LinearSVC(C=0.1, class_weight="balanced", max_iter=5000, random_state=42),
        "Random Forest": lambda: RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=42),
        "k-Nearest Neighbours": lambda: KNeighborsClassifier(n_neighbors=15, n_jobs=-1),
    }
    out = {"_note": "Same train and test split as the deep models. Scalers and PCA fitted on train only."}
    for set_name, (Xtr, Xte) in sets.items():
        for model_name, make in models.items():
            t = time.time()
            clf = make().fit(Xtr, y_tr)
            p = clf.predict(Xte)
            out[f"{model_name} | {set_name}"] = {
                "accuracy": round(100 * accuracy_score(y_te, p), 2),
                "macro_f1": round(100 * f1_score(y_te, p, average="macro", zero_division=0), 2),
                "weighted_f1": round(100 * f1_score(y_te, p, average="weighted", zero_division=0), 2),
                "per_class_f1": [round(100 * float(v), 2) for v in f1_score(y_te, p, labels=list(range(5)), average=None, zero_division=0)],
                "fit_seconds": round(time.time() - t, 1),
            }
            print(f"{set_name:<16} {model_name:<22} acc {out[f'{model_name} | {set_name}']['accuracy']:.2f}  macro F1 {out[f'{model_name} | {set_name}']['macro_f1']:.2f}", flush=True)
    json.dump(out, open("results/traditional_baselines.json", "w"), indent=2)


if __name__ == "__main__":
    main()
