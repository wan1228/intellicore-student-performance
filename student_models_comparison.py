"""
Student Academic Performance Prediction -- MODEL COMPARISON
SECJ3563 - Computer Intelligence - Group 8 (IntelliCore)

This script is the "rigorous" version used to fill the Results section.
It compares three models on the SAME data using 5-fold cross-validation:
    1. ANN  (our main model, PyTorch)
    2. Logistic Regression  (baseline)
    3. SVM                  (baseline)

Why cross-validation instead of one split?
    A single 80/20 split gives one number that can swing a lot by luck.
    5-fold CV trains/tests 5 times on different splits and reports the
    average +/- spread, which is far more trustworthy to report.

We again run two feature settings:
    Experiment A: WITH  G1 & G2   (earlier grades included)
    Experiment B: WITHOUT G1 & G2 (early-warning model -- our main result)

Because the data is imbalanced (many passes, few fails), every model uses
class weighting, and we report BOTH overall accuracy and 'fail recall'
(the % of at-risk students the model correctly flags).
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, recall_score

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# ----------------------------------------------------------------------
# 1. LOAD + LABEL
# ----------------------------------------------------------------------
DATA_FILE = "student-por.csv"            # ';' separated; 649 students
df = pd.read_csv(DATA_FILE, sep=";")
df["pass"] = (df["G3"] >= 10).astype(int)   # Pass=1 if G3>=10, else Fail=0


def get_features(use_earlier_grades: bool):
    """Return (X, y) ready for modelling for one experiment."""
    drop_cols = ["G3", "pass"]
    if not use_earlier_grades:
        drop_cols += ["G1", "G2"]
    X = df.drop(columns=drop_cols)
    X = pd.get_dummies(X, drop_first=True).values.astype(np.float32)   # text -> 0/1
    y = df["pass"].values
    return X, y


# ----------------------------------------------------------------------
# 2. THE ANN  (same architecture as the single-split script)
# ----------------------------------------------------------------------
def train_ann(X_tr, y_tr, X_te):
    torch.manual_seed(SEED)                 # keep the ANN deterministic
    n_features = X_tr.shape[1]
    model = nn.Sequential(
        nn.Linear(n_features, 64), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(64, 32),         nn.ReLU(),
        nn.Linear(32, 2),
    )
    # inverse-frequency class weights so 'fail' is not ignored
    counts = np.bincount(y_tr)
    weights = torch.tensor(counts.sum() / (2.0 * counts), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)

    X_tr_t = torch.tensor(X_tr); y_tr_t = torch.tensor(y_tr, dtype=torch.long)
    X_te_t = torch.tensor(X_te)

    model.train()
    for _ in range(200):
        opt.zero_grad()
        loss = loss_fn(model(X_tr_t), y_tr_t)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        return model(X_te_t).argmax(dim=1).numpy()


# ----------------------------------------------------------------------
# 3. CROSS-VALIDATION: train all 3 models on the SAME folds
# ----------------------------------------------------------------------
def cross_validate(use_earlier_grades: bool):
    X, y = get_features(use_earlier_grades)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # store per-fold (accuracy, fail_recall) for each model
    results = {"ANN": [], "Logistic Regression": [], "SVM": []}

    for tr_idx, te_idx in skf.split(X, y):
        X_tr, X_te = X[tr_idx], X[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]

        # scale within the fold (fit on train only)
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr).astype(np.float32)
        X_te = scaler.transform(X_te).astype(np.float32)

        # --- ANN ---
        p = train_ann(X_tr, y_tr, X_te)
        results["ANN"].append((accuracy_score(y_te, p),
                               recall_score(y_te, p, pos_label=0)))

        # --- Logistic Regression (balanced for the imbalance) ---
        lr = LogisticRegression(max_iter=1000, class_weight="balanced")
        lr.fit(X_tr, y_tr); p = lr.predict(X_te)
        results["Logistic Regression"].append((accuracy_score(y_te, p),
                                                recall_score(y_te, p, pos_label=0)))

        # --- SVM (balanced) ---
        svm = SVC(class_weight="balanced")
        svm.fit(X_tr, y_tr); p = svm.predict(X_te)
        results["SVM"].append((accuracy_score(y_te, p),
                               recall_score(y_te, p, pos_label=0)))

    # average each model across the 5 folds
    summary = {}
    for name, vals in results.items():
        vals = np.array(vals)
        summary[name] = {
            "acc_mean":  vals[:, 0].mean(), "acc_std":  vals[:, 0].std(),
            "rec_mean":  vals[:, 1].mean(), "rec_std":  vals[:, 1].std(),
        }
    return summary


def print_table(summary, title):
    print(f"\n{title}  (5-fold cross-validation, mean +/- std)")
    print("-" * 64)
    print(f"{'Model':<22}{'Accuracy':<18}{'Fail recall':<18}")
    print("-" * 64)
    for name, s in summary.items():
        acc = f"{s['acc_mean']*100:.1f}% +/- {s['acc_std']*100:.1f}"
        rec = f"{s['rec_mean']*100:.1f}% +/- {s['rec_std']*100:.1f}"
        print(f"{name:<22}{acc:<18}{rec:<18}")
    print("-" * 64)


# ----------------------------------------------------------------------
# 4. RUN BOTH EXPERIMENTS
# ----------------------------------------------------------------------
summary_A = cross_validate(use_earlier_grades=True)
summary_B = cross_validate(use_earlier_grades=False)

print_table(summary_A, "EXPERIMENT A: WITH G1 & G2")
print_table(summary_B, "EXPERIMENT B: WITHOUT G1 & G2  (early-warning, MAIN result)")

# ----------------------------------------------------------------------
# 5. COMPARISON CHART (Experiment B -- the one we report)
# ----------------------------------------------------------------------
models = list(summary_B.keys())
acc = [summary_B[m]["acc_mean"] * 100 for m in models]
rec = [summary_B[m]["rec_mean"] * 100 for m in models]
acc_err = [summary_B[m]["acc_std"] * 100 for m in models]
rec_err = [summary_B[m]["rec_std"] * 100 for m in models]

x = np.arange(len(models)); w = 0.35
fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(x - w/2, acc, w, yerr=acc_err, capsize=4, label="Accuracy")
ax.bar(x + w/2, rec, w, yerr=rec_err, capsize=4, label="Fail recall")
ax.set_xticks(x); ax.set_xticklabels(models)
ax.set_ylabel("Score (%)"); ax.set_ylim(0, 100)
ax.set_title("Model comparison (Experiment B: early-warning)\n5-fold CV")
ax.legend()
for i in range(len(models)):
    ax.text(x[i]-w/2, acc[i]+2, f"{acc[i]:.0f}", ha="center", fontsize=9)
    ax.text(x[i]+w/2, rec[i]+2, f"{rec[i]:.0f}", ha="center", fontsize=9)
plt.tight_layout()
plt.savefig("fig_model_comparison.png", dpi=120)
plt.close()
print("\nChart saved -> fig_model_comparison.png")
