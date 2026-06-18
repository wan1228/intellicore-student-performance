"""
Student Academic Performance Prediction using an Artificial Neural Network (ANN)
SECJ3563 - Computer Intelligence - Group 8 (IntelliCore)

Dataset : UCI Student Performance (Cortez & Silva, 2008)
Goal    : Predict whether a student PASSES or FAILS the final grade G3.
            PASS = G3 >= 10   |   FAIL = G3 < 10   (10/20 is the pass mark)

We run TWO experiments so you can compare and discuss them in the report:
  Experiment A: features INCLUDING G1 and G2 (earlier-period grades)
  Experiment B: features WITHOUT G1 and G2  -> the "early-warning" model

Why two? G1/G2 are already grades, so they make prediction almost trivial.
Experiment B is harder but matches the project goal: spotting at-risk students
*early*, before later grades exist.

The dataset is imbalanced (far more passes than fails), so we:
  - weight the loss by class frequency (so 'fail' is not ignored), and
  - report PER-CLASS recall, because catching fails is what actually matters.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")               # save figures to file, no screen needed
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report, recall_score)

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# ----------------------------------------------------------------------
# 1. LOAD DATA   (these CSVs use ';' as separator -- a common gotcha)
# ----------------------------------------------------------------------
DATA_FILE = "student-por.csv"       # 649 rows; use "student-mat.csv" for Math (395)
df = pd.read_csv(DATA_FILE, sep=";")
print(f"Loaded {DATA_FILE}: {df.shape[0]} students, {df.shape[1]} columns\n")

# ----------------------------------------------------------------------
# 2. DEFINE THE TARGET  (0-20 grade  ->  Pass=1 / Fail=0)
# ----------------------------------------------------------------------
df["pass"] = (df["G3"] >= 10).astype(int)
n_pass, n_fail = (df["pass"] == 1).sum(), (df["pass"] == 0).sum()
print(f"Class balance -> Pass: {n_pass}   Fail: {n_fail}   (imbalanced!)\n")


def run_experiment(use_earlier_grades: bool, tag: str, fname: str):
    # ------------------------------------------------------------------
    # 3. SELECT FEATURES
    # ------------------------------------------------------------------
    drop_cols = ["G3", "pass"]                   # never feed the answer in
    if not use_earlier_grades:
        drop_cols += ["G1", "G2"]
    X = df.drop(columns=drop_cols)
    y = df["pass"].values

    # ------------------------------------------------------------------
    # 4. PREPROCESS: text columns -> one-hot 0/1 columns
    # ------------------------------------------------------------------
    X = pd.get_dummies(X, drop_first=True).values.astype(np.float32)

    # split first (keep test set unseen), then scale
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr).astype(np.float32)
    X_te = scaler.transform(X_te).astype(np.float32)

    X_tr_t = torch.tensor(X_tr); y_tr_t = torch.tensor(y_tr, dtype=torch.long)
    X_te_t = torch.tensor(X_te); y_te_t = torch.tensor(y_te, dtype=torch.long)

    # ------------------------------------------------------------------
    # 5. BUILD THE ANN   input -> 64 -> 32 -> 2(Fail,Pass)
    # ------------------------------------------------------------------
    n_features = X_tr.shape[1]
    model = nn.Sequential(
        nn.Linear(n_features, 64), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(64, 32),         nn.ReLU(),
        nn.Linear(32, 2),
    )

    # class weights = inverse frequency, so 'fail' is not ignored
    counts = np.bincount(y_tr)
    weights = torch.tensor(counts.sum() / (2.0 * counts), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # ------------------------------------------------------------------
    # 6. TRAIN  (record loss for the training curve figure)
    # ------------------------------------------------------------------
    EPOCHS = 200
    losses = []
    for _ in range(EPOCHS):
        model.train()
        optimizer.zero_grad()
        loss = loss_fn(model(X_tr_t), y_tr_t)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    # ------------------------------------------------------------------
    # 7. EVALUATE on unseen test data
    # ------------------------------------------------------------------
    model.eval()
    with torch.no_grad():
        preds = model(X_te_t).argmax(dim=1).numpy()

    acc = accuracy_score(y_te, preds)
    fail_recall = recall_score(y_te, preds, pos_label=0)   # % of real fails caught
    cm = confusion_matrix(y_te, preds)

    print(f"=== {tag} ===")
    print(f"  Features used     : {n_features}")
    print(f"  Overall accuracy  : {acc*100:.1f}%")
    print(f"  Fail recall       : {fail_recall*100:.1f}%   <- % of at-risk students caught")
    print(classification_report(y_te, preds, target_names=["Fail", "Pass"]))

    # ------------------------------------------------------------------
    # 8. FIGURES for the report (training curve + confusion matrix)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(losses)
    ax1.set_title(f"Training loss\n{tag}")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")

    im = ax2.imshow(cm, cmap="Blues")
    ax2.set_title("Confusion matrix")
    ax2.set_xticks([0, 1]); ax2.set_xticklabels(["Fail", "Pass"])
    ax2.set_yticks([0, 1]); ax2.set_yticklabels(["Fail", "Pass"])
    ax2.set_xlabel("Predicted"); ax2.set_ylabel("Actual")
    for i in range(2):
        for j in range(2):
            ax2.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max()/2 else "black")
    plt.tight_layout()
    plt.savefig(fname, dpi=120)
    plt.close()
    print(f"  Figure saved -> {fname}\n")
    return acc, fail_recall


run_experiment(True,  "Experiment A: WITH G1 & G2",                 "figA_with_grades.png")
run_experiment(False, "Experiment B: WITHOUT G1 & G2 (early warn)", "figB_early_warning.png")
