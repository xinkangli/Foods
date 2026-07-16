# -*- coding: utf-8 -*-
"""
9 comparison models for FoodDarkNet project.
Modified:
1. No 5-fold cross-validation.
2. Use one train/test split.
3. Classification metrics: ACC, AUC, F1, SP, SE.
4. Regression metrics: R2, RMSE.
5. Save results to CSV.
"""

import numpy as np
import csv
import os
import warnings
warnings.filterwarnings("ignore")

from collections import Counter
from scipy import sparse

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    r2_score,
    mean_squared_error,
    roc_auc_score,
    confusion_matrix
)

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    RandomForestRegressor
)
from sklearn.svm import SVC, SVR
from sklearn.linear_model import LogisticRegression, Ridge

import xgboost as xgb

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


DATA = "/DATA/lxk/lxkzero/claude/food/data/GNPS_FoodOmics"
OUT = "/DATA/lxk/lxkzero/claude/food/results"
os.makedirs(OUT, exist_ok=True)

TOP_N = 5000
TARGETS = ["energy_kcal", "protein_g", "fat_g", "carb_g"]
MIN_CLASS = 20
EPOCHS = 60
BATCH = 256
LR = 1e-3
TEST_SIZE = 0.2
SEED = 42


# ==================================================
# Load data
# ==================================================

print("Loading data...")

mat_full = sparse.load_npz(f"{DATA}/feature_matrix_filtered.npz").tocsr()
pca50 = np.load(f"{DATA}/pca_embedding_50.npy").astype(np.float32)

labels = []
with open(f"{DATA}/food_samples_labels.tsv") as f:
    for row in csv.DictReader(f, delimiter="\t"):
        labels.append(row)

nutr = {}
with open(f"{DATA}/sample_nutrition_labels_extended.tsv") as f:
    for row in csv.DictReader(f, delimiter="\t"):
        fn = row["filename"]
        vals = {}
        for t in TARGETS:
            try:
                v = float(row[t])
                vals[t] = v if not np.isnan(v) else np.nan
            except Exception:
                vals[t] = np.nan
        nutr[fn] = vals

freq = np.asarray(mat_full.sum(axis=0)).ravel()
top_idx = np.argsort(freq)[::-1][:TOP_N]
X_full = mat_full[:, top_idx].toarray().astype(np.float32)

g1_raw = [r["sample_type_group1"].strip() for r in labels]
fe_raw = [r["fermented"].strip() for r in labels]

bad = {"", "not entered", "not collected", "not provided"}

g1_keep = {
    k for k, v in Counter(v for v in g1_raw if v not in bad).items()
    if v >= MIN_CLASS
}

valid = [
    i for i, row in enumerate(labels)
    if g1_raw[i] in g1_keep
    and fe_raw[i] not in bad
    and (fn := row.get("filename", "")) in nutr
    and not all(np.isnan(nutr[fn].get(t, np.nan)) for t in TARGETS)
]

print(f"Valid samples: {len(valid)}")

X = X_full[valid]
X_pca = pca50[valid]

g1_vals = [g1_raw[i] for i in valid]
fe_vals = [fe_raw[i] for i in valid]
fnames = [labels[i].get("filename", "") for i in valid]

le_g1 = LabelEncoder()
y_g1 = le_g1.fit_transform(g1_vals)

le_fe = LabelEncoder()
y_fe = le_fe.fit_transform(fe_vals)

cw_g1 = compute_class_weight(
    class_weight="balanced",
    classes=le_g1.classes_,
    y=g1_vals
)

cw_fe = compute_class_weight(
    class_weight="balanced",
    classes=le_fe.classes_,
    y=fe_vals
)

Y_nutr = np.full((len(valid), len(TARGETS)), np.nan, dtype=np.float32)

for j, fn in enumerate(fnames):
    if fn in nutr:
        for k, t in enumerate(TARGETS):
            Y_nutr[j, k] = nutr[fn].get(t, np.nan)


# ==================================================
# Metrics
# ==================================================

def calc_sp_se(y_true, y_pred, n_classes):
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(n_classes))

    sp_list = []
    se_list = []

    for i in range(n_classes):
        TP = cm[i, i]
        FN = cm[i, :].sum() - TP
        FP = cm[:, i].sum() - TP
        TN = cm.sum() - TP - FN - FP

        SE = TP / (TP + FN + 1e-8)
        SP = TN / (TN + FP + 1e-8)

        se_list.append(SE)
        sp_list.append(SP)

    return float(np.mean(sp_list)), float(np.mean(se_list))


def calc_auc(y_true, y_prob, n_classes):
    try:
        if n_classes == 2:
            return float(roc_auc_score(y_true, y_prob[:, 1]))
        else:
            return float(
                roc_auc_score(
                    y_true,
                    y_prob,
                    multi_class="ovr",
                    average="macro"
                )
            )
    except Exception:
        return np.nan


def cls_metrics(y_true, y_pred, y_prob, n_classes):
    sp, se = calc_sp_se(y_true, y_pred, n_classes)

    return {
        "ACC": accuracy_score(y_true, y_pred),
        "AUC": calc_auc(y_true, y_prob, n_classes),
        "F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "SP": sp,
        "SE": se
    }


results = []


def save_cls_result(model_name, task, y_true, y_pred, y_prob, n_classes):
    m = cls_metrics(y_true, y_pred, y_prob, n_classes)

    for metric_name, metric_value in m.items():
        results.append({
            "model": model_name,
            "task": task,
            "metric": metric_name,
            "value": metric_value,
            "n": len(y_true)
        })


def save_reg_result(model_name, task, y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    results.append({
        "model": model_name,
        "task": task,
        "metric": "R2",
        "value": r2,
        "n": len(y_true)
    })

    results.append({
        "model": model_name,
        "task": task,
        "metric": "RMSE",
        "value": rmse,
        "n": len(y_true)
    })


# ==================================================
# One train/test split
# ==================================================

idx = np.arange(len(valid))

train_idx, test_idx = train_test_split(
    idx,
    test_size=TEST_SIZE,
    random_state=SEED,
    stratify=y_g1
)

X_train = X[train_idx]
X_test = X[test_idx]

X_pca_train = X_pca[train_idx]
X_pca_test = X_pca[test_idx]

y_g1_train = y_g1[train_idx]
y_g1_test = y_g1[test_idx]

y_fe_train = y_fe[train_idx]
y_fe_test = y_fe[test_idx]

Y_train = Y_nutr[train_idx]
Y_test = Y_nutr[test_idx]


# ==================================================
# M1: XGBoost
# ==================================================

print("\nM1: XGBoost...")

clf = xgb.XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.5,
    eval_metric="mlogloss",
    n_jobs=-1,
    random_state=SEED
)

sw = np.array([cw_g1[y] for y in y_g1_train])
clf.fit(X_train, y_g1_train, sample_weight=sw)
pred = clf.predict(X_test)
prob = clf.predict_proba(X_test)
save_cls_result("M1_XGBoost", "Group1", y_g1_test, pred, prob, len(le_g1.classes_))

clf = xgb.XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.5,
    eval_metric="mlogloss",
    n_jobs=-1,
    random_state=SEED
)

sw = np.array([cw_fe[y] for y in y_fe_train])
clf.fit(X_train, y_fe_train, sample_weight=sw)
pred = clf.predict(X_test)
prob = clf.predict_proba(X_test)
save_cls_result("M1_XGBoost", "Fermented", y_fe_test, pred, prob, len(le_fe.classes_))

for k, t in enumerate(TARGETS):
    train_mask = ~np.isnan(Y_train[:, k])
    test_mask = ~np.isnan(Y_test[:, k])

    if train_mask.sum() > 10 and test_mask.sum() > 5:
        reg = xgb.XGBRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.5,
            n_jobs=-1,
            random_state=SEED
        )

        reg.fit(X_train[train_mask], Y_train[train_mask, k])
        pred = reg.predict(X_test[test_mask])
        save_reg_result("M1_XGBoost", t, Y_test[test_mask, k], pred)


# ==================================================
# M2: Extra Trees
# ==================================================

print("\nM2: Extra Trees...")

clf = ExtraTreesClassifier(
    n_estimators=200,
    max_features="sqrt",
    class_weight="balanced",
    n_jobs=-1,
    random_state=SEED
)

clf.fit(X_train, y_g1_train)
pred = clf.predict(X_test)
prob = clf.predict_proba(X_test)
save_cls_result("M2_ExtraTrees", "Group1", y_g1_test, pred, prob, len(le_g1.classes_))

clf = ExtraTreesClassifier(
    n_estimators=200,
    max_features="sqrt",
    class_weight="balanced",
    n_jobs=-1,
    random_state=SEED
)

clf.fit(X_train, y_fe_train)
pred = clf.predict(X_test)
prob = clf.predict_proba(X_test)
save_cls_result("M2_ExtraTrees", "Fermented", y_fe_test, pred, prob, len(le_fe.classes_))


# ==================================================
# M3: SVM on PCA50
# ==================================================

print("\nM3: SVM on PCA50...")

sc = StandardScaler()
Xtr = sc.fit_transform(X_pca_train)
Xte = sc.transform(X_pca_test)

clf = SVC(
    kernel="rbf",
    C=10,
    gamma="scale",
    class_weight="balanced",
    probability=True,
    random_state=SEED
)

clf.fit(Xtr, y_g1_train)
pred = clf.predict(Xte)
prob = clf.predict_proba(Xte)
save_cls_result("M3_SVM_PCA50", "Group1", y_g1_test, pred, prob, len(le_g1.classes_))

clf = SVC(
    kernel="rbf",
    C=10,
    gamma="scale",
    class_weight="balanced",
    probability=True,
    random_state=SEED
)

clf.fit(Xtr, y_fe_train)
pred = clf.predict(Xte)
prob = clf.predict_proba(Xte)
save_cls_result("M3_SVM_PCA50", "Fermented", y_fe_test, pred, prob, len(le_fe.classes_))

for k, t in enumerate(TARGETS):
    train_mask = ~np.isnan(Y_train[:, k])
    test_mask = ~np.isnan(Y_test[:, k])

    if train_mask.sum() > 10 and test_mask.sum() > 5:
        reg = SVR(kernel="rbf", C=10, gamma="scale")
        reg.fit(Xtr[train_mask], Y_train[train_mask, k])
        pred = reg.predict(Xte[test_mask])
        save_reg_result("M3_SVM_PCA50", t, Y_test[test_mask, k], pred)


# ==================================================
# M4: Logistic Regression + Ridge
# ==================================================

print("\nM4: Logistic Regression + Ridge...")

clf = LogisticRegression(
    C=1.0,
    class_weight="balanced",
    max_iter=1000,
    random_state=SEED
)

clf.fit(Xtr, y_g1_train)
pred = clf.predict(Xte)
prob = clf.predict_proba(Xte)
save_cls_result("M4_Logistic_Ridge", "Group1", y_g1_test, pred, prob, len(le_g1.classes_))

clf = LogisticRegression(
    C=1.0,
    class_weight="balanced",
    max_iter=1000,
    random_state=SEED
)

clf.fit(Xtr, y_fe_train)
pred = clf.predict(Xte)
prob = clf.predict_proba(Xte)
save_cls_result("M4_Logistic_Ridge", "Fermented", y_fe_test, pred, prob, len(le_fe.classes_))

for k, t in enumerate(TARGETS):
    train_mask = ~np.isnan(Y_train[:, k])
    test_mask = ~np.isnan(Y_test[:, k])

    if train_mask.sum() > 10 and test_mask.sum() > 5:
        reg = Ridge(alpha=1.0)
        reg.fit(Xtr[train_mask], Y_train[train_mask, k])
        pred = reg.predict(Xte[test_mask])
        save_reg_result("M4_Logistic_Ridge", t, Y_test[test_mask, k], pred)


# ==================================================
# M5: Single-task MLP
# ==================================================

print("\nM5: Single-task MLP...")


class SingleMLP(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.Linear(128, out_dim)
        )

    def forward(self, x):
        return self.net(x)


def train_single_cls(X_tr, y_tr, X_val, n_cls, cw):
    sc = StandardScaler()
    X_tr = sc.fit_transform(X_tr)
    X_val = sc.transform(X_val)

    xt = torch.tensor(X_tr, dtype=torch.float32)
    xv = torch.tensor(X_val, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.long)

    ds = TensorDataset(xt, yt)
    loader = DataLoader(ds, batch_size=BATCH, shuffle=True)

    model = SingleMLP(X_tr.shape[1], n_cls)

    opt = torch.optim.Adam(
        model.parameters(),
        lr=LR,
        weight_decay=1e-4
    )

    ce = nn.CrossEntropyLoss(
        weight=torch.tensor(cw, dtype=torch.float32)
    )

    for _ in range(EPOCHS):
        model.train()

        for xb, yb in loader:
            opt.zero_grad()
            loss = ce(model(xb), yb)
            loss.backward()
            opt.step()

    model.eval()

    with torch.no_grad():
        logits = model(xv)
        prob = torch.softmax(logits, dim=1).numpy()
        pred = prob.argmax(axis=1)

    return pred, prob


def train_single_reg(X_tr, y_tr, X_val):
    sc = StandardScaler()
    X_tr = sc.fit_transform(X_tr)
    X_val = sc.transform(X_val)

    nm = y_tr.mean()
    ns = y_tr.std() + 1e-8

    xt = torch.tensor(X_tr, dtype=torch.float32)
    yt = torch.tensor((y_tr - nm) / ns, dtype=torch.float32).unsqueeze(1)
    xv = torch.tensor(X_val, dtype=torch.float32)

    ds = TensorDataset(xt, yt)
    loader = DataLoader(ds, batch_size=BATCH, shuffle=True)

    model = SingleMLP(X_tr.shape[1], 1)

    opt = torch.optim.Adam(
        model.parameters(),
        lr=LR,
        weight_decay=1e-4
    )

    mse = nn.MSELoss()

    for _ in range(EPOCHS):
        model.train()

        for xb, yb in loader:
            opt.zero_grad()
            loss = mse(model(xb), yb)
            loss.backward()
            opt.step()

    model.eval()

    with torch.no_grad():
        pred = model(xv).numpy().ravel() * ns + nm

    return pred


pred, prob = train_single_cls(
    X_train,
    y_g1_train,
    X_test,
    len(le_g1.classes_),
    cw_g1
)
save_cls_result("M5_SingleTask_MLP", "Group1", y_g1_test, pred, prob, len(le_g1.classes_))

pred, prob = train_single_cls(
    X_train,
    y_fe_train,
    X_test,
    len(le_fe.classes_),
    cw_fe
)
save_cls_result("M5_SingleTask_MLP", "Fermented", y_fe_test, pred, prob, len(le_fe.classes_))

for k, t in enumerate(TARGETS):
    train_mask = ~np.isnan(Y_train[:, k])
    test_mask = ~np.isnan(Y_test[:, k])

    if train_mask.sum() > 10 and test_mask.sum() > 5:
        pred = train_single_reg(
            X_train[train_mask],
            Y_train[train_mask, k],
            X_test[test_mask]
        )
        save_reg_result("M5_SingleTask_MLP", t, Y_test[test_mask, k], pred)


# ==================================================
# M6: PCA50 + RF
# ==================================================

print("\nM6: PCA50 + RF...")

clf = RandomForestClassifier(
    n_estimators=200,
    max_features="sqrt",
    class_weight="balanced",
    n_jobs=-1,
    random_state=SEED
)

clf.fit(X_pca_train, y_g1_train)
pred = clf.predict(X_pca_test)
prob = clf.predict_proba(X_pca_test)
save_cls_result("M6_PCA50_RF", "Group1", y_g1_test, pred, prob, len(le_g1.classes_))

clf = RandomForestClassifier(
    n_estimators=200,
    max_features="sqrt",
    class_weight="balanced",
    n_jobs=-1,
    random_state=SEED
)

clf.fit(X_pca_train, y_fe_train)
pred = clf.predict(X_pca_test)
prob = clf.predict_proba(X_pca_test)
save_cls_result("M6_PCA50_RF", "Fermented", y_fe_test, pred, prob, len(le_fe.classes_))

for k, t in enumerate(TARGETS):
    train_mask = ~np.isnan(Y_train[:, k])
    test_mask = ~np.isnan(Y_test[:, k])

    if train_mask.sum() > 10 and test_mask.sum() > 5:
        reg = RandomForestRegressor(
            n_estimators=200,
            n_jobs=-1,
            random_state=SEED
        )

        reg.fit(X_pca_train[train_mask], Y_train[train_mask, k])
        pred = reg.predict(X_pca_test[test_mask])
        save_reg_result("M6_PCA50_RF", t, Y_test[test_mask, k], pred)


# ==================================================
# Save results
# ==================================================

out_path = f"{OUT}/comparison_results_single_split.csv"

with open(out_path, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "model",
            "task",
            "metric",
            "value",
            "n",
            "test_size",
            "seed"
        ]
    )

    writer.writeheader()

    for r in results:
        writer.writerow({
            "model": r["model"],
            "task": r["task"],
            "metric": r["metric"],
            "value": f"{r['value']:.6f}",
            "n": r["n"],
            "test_size": TEST_SIZE,
            "seed": SEED
        })


print(f"\nSaved: {out_path}")
print(f"Total result rows: {len(results)}")

print("\n=== Classification Summary ===")
for r in results:
    if r["task"] in ["Group1", "Fermented"]:
        print(
            f"{r['model']:<25} "
            f"{r['task']:<12} "
            f"{r['metric']:<5} "
            f"{r['value']:.4f}"
        )

print("\n=== Regression Summary ===")
for r in results:
    if r["task"] in TARGETS:
        print(
            f"{r['model']:<25} "
            f"{r['task']:<15} "
            f"{r['metric']:<6} "
            f"{r['value']:.4f}"
        )