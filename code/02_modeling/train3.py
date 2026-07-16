# -*- coding: utf-8 -*-
"""
FoodDarkNet-XD
Cross-Attention Deep Model + XGBoost-guided Distillation + Probability Fusion

Classification metrics:
ACC, AUC, F1, SP, SE

Regression metrics:
R2, RMSE

Output:
darknet_xd_all_metrics.csv
"""

import copy
import numpy as np
import csv
import os
import warnings
warnings.filterwarnings("ignore")

from collections import Counter
from scipy import sparse

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    r2_score,
    mean_squared_error
)

from xgboost import XGBClassifier, XGBRegressor

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


# ==================================================
# Config
# ==================================================

DATA = "/DATA/lxk/lxkzero/claude/food/data/GNPS_FoodOmics"
OUT = "/DATA/lxk/lxkzero/claude/food/results"
os.makedirs(OUT, exist_ok=True)

TOP_KNOWN = 500
TOP_DARK = 4500

MAX_EPOCHS = 120
PATIENCE = 15
BATCH = 256
LR = 1e-3
D_MODEL = 128

TARGETS = ["energy_kcal", "protein_g", "fat_g", "carb_g"]
MIN_CLASS = 20

LOSS_G1 = 0.7
LOSS_XGB_DISTILL = 0.3
LOSS_FE = 0.5
LOSS_REG = 0.1

FUSION_DEEP = 0.65
FUSION_XGB = 0.35

SEED = 42
N_SPLITS = 5

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


def seed_everything(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


seed_everything(SEED)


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


def classification_metrics(y_true, y_pred, y_prob, n_classes):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    auc = calc_auc(y_true, y_prob, n_classes)
    sp, se = calc_sp_se(y_true, y_pred, n_classes)

    return {
        "ACC": acc,
        "AUC": auc,
        "F1": f1,
        "SP": sp,
        "SE": se
    }


# ==================================================
# XGBoost builders
# ==================================================

def build_xgb_classifier(n_classes, seed=42):
    if n_classes == 2:
        objective = "binary:logistic"
        eval_metric = "auc"
    else:
        objective = "multi:softprob"
        eval_metric = "mlogloss"

    return XGBClassifier(
        objective=objective,
        eval_metric=eval_metric,
        n_estimators=900,
        learning_rate=0.02,
        max_depth=5,
        min_child_weight=3,
        subsample=0.85,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=3.0,
        tree_method="hist",
        random_state=seed,
        n_jobs=-1
    )


def build_xgb_regressor(seed=42):
    return XGBRegressor(
        objective="reg:squarederror",
        n_estimators=900,
        learning_rate=0.02,
        max_depth=5,
        min_child_weight=3,
        subsample=0.85,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=3.0,
        tree_method="hist",
        random_state=seed,
        n_jobs=-1
    )


# ==================================================
# Load data
# ==================================================

print("Loading data...")

mat = sparse.load_npz(f"{DATA}/feature_matrix_filtered.npz").tocsr()

labels = []
with open(f"{DATA}/food_samples_labels.tsv") as f:
    for row in csv.DictReader(f, delimiter="\t"):
        labels.append(row)

all_features = []
with open(f"{DATA}/feature_matrix_features.txt") as f:
    for row in csv.DictReader(f, delimiter="\t"):
        all_features.append(row)

freq_mask = np.load(f"{DATA}/feature_freq_mask.npy")

features = [
    all_features[i]
    for i in range(len(all_features))
    if freq_mask[i]
]

is_known = np.array(
    [f["library_id"] not in ("N/A", "", "nan") for f in features],
    dtype=bool
)

freq = np.asarray(mat.sum(axis=0)).ravel()

known_cols = np.where(is_known)[0]
dark_cols = np.where(~is_known)[0]

top_known_idx = known_cols[np.argsort(freq[known_cols])[::-1][:TOP_KNOWN]]
top_dark_idx = dark_cols[np.argsort(freq[dark_cols])[::-1][:TOP_DARK]]

X_known = mat[:, top_known_idx].toarray().astype(np.float32)
X_dark = mat[:, top_dark_idx].toarray().astype(np.float32)

print(f"Known: {TOP_KNOWN}, Dark: {TOP_DARK}")


# ==================================================
# Nutrition labels
# ==================================================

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

Xk = X_known[valid]
Xd = X_dark[valid]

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

weight_g1 = torch.tensor(cw_g1, dtype=torch.float32).to(device)
weight_fe = torch.tensor(cw_fe, dtype=torch.float32).to(device)

Y_nutr = np.full((len(valid), len(TARGETS)), np.nan, dtype=np.float32)

for j, fn in enumerate(fnames):
    if fn in nutr:
        for k, t in enumerate(TARGETS):
            Y_nutr[j, k] = nutr[fn].get(t, np.nan)


# ==================================================
# Model
# ==================================================

class CrossAttentionFusion(nn.Module):
    def __init__(self, n_known, n_dark, n_g1, n_fe, n_reg, d=D_MODEL):
        super().__init__()

        self.enc_known = nn.Sequential(
            nn.Linear(n_known, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.35),

            nn.Linear(256, d),
            nn.BatchNorm1d(d),
            nn.ReLU()
        )

        self.enc_dark = nn.Sequential(
            nn.Linear(n_dark, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.35),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.25),

            nn.Linear(256, d),
            nn.BatchNorm1d(d),
            nn.ReLU()
        )

        self.q_kn = nn.Linear(d, d, bias=False)
        self.k_dk = nn.Linear(d, d, bias=False)
        self.v_dk = nn.Linear(d, d, bias=False)

        self.q_dk = nn.Linear(d, d, bias=False)
        self.k_kn = nn.Linear(d, d, bias=False)
        self.v_kn = nn.Linear(d, d, bias=False)

        self.scale = d ** -0.5

        self.norm_kn = nn.LayerNorm(d)
        self.norm_dk = nn.LayerNorm(d)

        self.fusion = nn.Sequential(
            nn.Linear(2 * d, 256),
            nn.ReLU(),
            nn.Dropout(0.20),

            nn.Linear(256, 128),
            nn.ReLU()
        )

        self.head_g1 = nn.Linear(128, n_g1)
        self.head_fe = nn.Linear(128, n_fe)
        self.head_reg = nn.Linear(128, n_reg)

    def extract_features(self, x_known, x_dark):
        hk = self.enc_known(x_known).unsqueeze(1)
        hd = self.enc_dark(x_dark).unsqueeze(1)

        q = self.q_kn(hk)
        k = self.k_dk(hd)
        v = self.v_dk(hd)

        attn_kn = F.softmax(
            torch.bmm(q, k.transpose(1, 2)) * self.scale,
            dim=-1
        )

        hk2 = self.norm_kn(
            (hk + torch.bmm(attn_kn, v)).squeeze(1)
        )

        q = self.q_dk(hd)
        k = self.k_kn(hk)
        v = self.v_kn(hk)

        attn_dk = F.softmax(
            torch.bmm(q, k.transpose(1, 2)) * self.scale,
            dim=-1
        )

        hd2 = self.norm_dk(
            (hd + torch.bmm(attn_dk, v)).squeeze(1)
        )

        h = self.fusion(torch.cat([hk2, hd2], dim=1))

        return h

    def forward(self, x_known, x_dark):
        h = self.extract_features(x_known, x_dark)

        return self.head_g1(h), self.head_fe(h), self.head_reg(h)


# ==================================================
# Train one fold
# ==================================================

def train_fold(
    Xk_tr, Xd_tr, y_g1_tr, y_fe_tr, Y_nutr_tr,
    Xk_val, Xd_val, y_g1_val, y_fe_val, Y_nutr_val,
    fold_seed=42
):
    seed_everything(fold_seed)

    # ------------------------------
    # Scaling for deep model
    # ------------------------------

    sk = StandardScaler()
    Xk_tr_s = sk.fit_transform(Xk_tr).astype(np.float32)
    Xk_val_s = sk.transform(Xk_val).astype(np.float32)

    sd = StandardScaler()
    Xd_tr_s = sd.fit_transform(Xd_tr).astype(np.float32)
    Xd_val_s = sd.transform(Xd_val).astype(np.float32)

    # ------------------------------
    # XGBoost teacher on raw concatenated features
    # ------------------------------

    X_tr_xgb = np.concatenate([Xk_tr, Xd_tr], axis=1).astype(np.float32)
    X_val_xgb = np.concatenate([Xk_val, Xd_val], axis=1).astype(np.float32)

    teacher_g1 = build_xgb_classifier(len(le_g1.classes_), seed=fold_seed)
    teacher_g1.fit(X_tr_xgb, y_g1_tr)

    xgb_prob_tr = teacher_g1.predict_proba(X_tr_xgb).astype(np.float32)
    xgb_prob_val = teacher_g1.predict_proba(X_val_xgb).astype(np.float32)

    # Fermented teacher is only used for final optional comparison/fusion later
    teacher_fe = build_xgb_classifier(len(le_fe.classes_), seed=fold_seed)
    teacher_fe.fit(X_tr_xgb, y_fe_tr)
    xgb_prob_fe_val = teacher_fe.predict_proba(X_val_xgb).astype(np.float32)

    # ------------------------------
    # Regression normalization
    # ------------------------------

    nm = np.nanmean(Y_nutr_tr, axis=0)
    ns = np.nanstd(Y_nutr_tr, axis=0) + 1e-8
    Yn_tr = (Y_nutr_tr - nm) / ns

    xkt = torch.tensor(Xk_tr_s, dtype=torch.float32)
    xdt = torch.tensor(Xd_tr_s, dtype=torch.float32)

    xkv = torch.tensor(Xk_val_s, dtype=torch.float32).to(device)
    xdv = torch.tensor(Xd_val_s, dtype=torch.float32).to(device)

    ynt = torch.tensor(
        np.nan_to_num(Yn_tr, nan=0.0),
        dtype=torch.float32
    )

    msk_tr = torch.tensor(
        ~np.isnan(Y_nutr_tr),
        dtype=torch.float32
    )

    xgb_prob_tensor = torch.tensor(xgb_prob_tr, dtype=torch.float32)

    ds = TensorDataset(
        xkt,
        xdt,
        torch.tensor(y_g1_tr, dtype=torch.long),
        torch.tensor(y_fe_tr, dtype=torch.long),
        ynt,
        msk_tr,
        xgb_prob_tensor
    )

    loader = DataLoader(
        ds,
        batch_size=BATCH,
        shuffle=True,
        pin_memory=torch.cuda.is_available()
    )

    model = CrossAttentionFusion(
        TOP_KNOWN,
        TOP_DARK,
        len(le_g1.classes_),
        len(le_fe.classes_),
        len(TARGETS)
    ).to(device)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-4
    )

    sch = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt,
        T_max=MAX_EPOCHS
    )

    ce_g1 = nn.CrossEntropyLoss(weight=weight_g1)
    ce_fe = nn.CrossEntropyLoss(weight=weight_fe)
    mse_fn = nn.MSELoss(reduction="none")

    best_f1 = -1.0
    best_state = None
    wait = 0

    for ep in range(1, MAX_EPOCHS + 1):
        model.train()

        for xkb, xdb, yg1b, yfeb, ynb, mb, xgb_pb in loader:
            xkb = xkb.to(device)
            xdb = xdb.to(device)
            yg1b = yg1b.to(device)
            yfeb = yfeb.to(device)
            ynb = ynb.to(device)
            mb = mb.to(device)
            xgb_pb = xgb_pb.to(device)

            opt.zero_grad()

            og1, ofe, oreg = model(xkb, xdb)

            ce_loss = ce_g1(og1, yg1b)
            fe_loss = ce_fe(ofe, yfeb)

            reg_loss = (
                mse_fn(oreg, ynb) * mb
            ).sum() / (mb.sum() + 1e-8)

            distill_loss = F.kl_div(
                F.log_softmax(og1, dim=1),
                xgb_pb,
                reduction="batchmean"
            )

            loss = (
                LOSS_G1 * ce_loss
                + LOSS_XGB_DISTILL * distill_loss
                + LOSS_FE * fe_loss
                + LOSS_REG * reg_loss
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        sch.step()

        model.eval()

        with torch.no_grad():
            og1v, _, _ = model(xkv, xdv)

        deep_prob_val_tmp = F.softmax(og1v, dim=1).detach().cpu().numpy()

        final_prob_tmp = (
            FUSION_DEEP * deep_prob_val_tmp
            + FUSION_XGB * xgb_prob_val
        )

        final_pred_tmp = final_prob_tmp.argmax(axis=1)

        val_f1 = f1_score(
            y_g1_val,
            final_pred_tmp,
            average="macro",
            zero_division=0
        )

        if val_f1 > best_f1 + 1e-5:
            best_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        og1v, ofev, oregv = model(xkv, xdv)

    deep_prob_g1 = F.softmax(og1v, dim=1).detach().cpu().numpy()
    deep_prob_fe = F.softmax(ofev, dim=1).detach().cpu().numpy()

    final_prob_g1 = (
        FUSION_DEEP * deep_prob_g1
        + FUSION_XGB * xgb_prob_val
    )

    final_prob_fe = (
        FUSION_DEEP * deep_prob_fe
        + FUSION_XGB * xgb_prob_fe_val
    )

    pred_g1 = final_prob_g1.argmax(axis=1)
    pred_fe = final_prob_fe.argmax(axis=1)

    metrics_g1 = classification_metrics(
        y_true=y_g1_val,
        y_pred=pred_g1,
        y_prob=final_prob_g1,
        n_classes=len(le_g1.classes_)
    )

    metrics_fe = classification_metrics(
        y_true=y_fe_val,
        y_pred=pred_fe,
        y_prob=final_prob_fe,
        n_classes=len(le_fe.classes_)
    )

    # ------------------------------
    # Regression: deep prediction + XGB regression fusion
    # ------------------------------

    deep_reg_pred = oregv.detach().cpu().numpy() * ns + nm

    metrics_reg = {}

    for k, t in enumerate(TARGETS):
        train_mask = ~np.isnan(Y_nutr_tr[:, k])
        val_mask = ~np.isnan(Y_nutr_val[:, k])

        if train_mask.sum() > 20 and val_mask.sum() > 10:
            teacher_reg = build_xgb_regressor(seed=fold_seed)
            teacher_reg.fit(
                X_tr_xgb[train_mask],
                Y_nutr_tr[train_mask, k]
            )

            xgb_reg_pred = teacher_reg.predict(X_val_xgb)

            final_reg_pred = (
                FUSION_DEEP * deep_reg_pred[:, k]
                + FUSION_XGB * xgb_reg_pred
            )

            r2 = r2_score(
                Y_nutr_val[val_mask, k],
                final_reg_pred[val_mask]
            )

            rmse = np.sqrt(
                mean_squared_error(
                    Y_nutr_val[val_mask, k],
                    final_reg_pred[val_mask]
                )
            )
        else:
            r2 = np.nan
            rmse = np.nan

        metrics_reg[t] = {
            "R2": r2,
            "RMSE": rmse
        }

    return metrics_g1, metrics_fe, metrics_reg


# ==================================================
# 5-fold CV
# ==================================================

print("\nRunning 5-fold CV: FoodDarkNet-XD...")

kf = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=SEED
)

fold_rows = []

for fold, (tr_idx, val_idx) in enumerate(kf.split(Xk, y_g1), start=1):
    print(f"Fold {fold}/{N_SPLITS}...", end=" ", flush=True)

    metrics_g1, metrics_fe, metrics_reg = train_fold(
        Xk[tr_idx],
        Xd[tr_idx],
        y_g1[tr_idx],
        y_fe[tr_idx],
        Y_nutr[tr_idx],
        Xk[val_idx],
        Xd[val_idx],
        y_g1[val_idx],
        y_fe[val_idx],
        Y_nutr[val_idx],
        fold_seed=SEED + fold
    )

    for metric_name, metric_value in metrics_g1.items():
        fold_rows.append({
            "fold": fold,
            "task": "Group1_broad",
            "metric": metric_name,
            "value": metric_value
        })

    for metric_name, metric_value in metrics_fe.items():
        fold_rows.append({
            "fold": fold,
            "task": "Fermented_binary",
            "metric": metric_name,
            "value": metric_value
        })

    for target_name, reg_metrics in metrics_reg.items():
        for metric_name, metric_value in reg_metrics.items():
            fold_rows.append({
                "fold": fold,
                "task": target_name,
                "metric": metric_name,
                "value": metric_value
            })

    print(
        f"G1_ACC={metrics_g1['ACC']:.4f} "
        f"G1_AUC={metrics_g1['AUC']:.4f} "
        f"G1_F1={metrics_g1['F1']:.4f} "
        f"G1_SP={metrics_g1['SP']:.4f} "
        f"G1_SE={metrics_g1['SE']:.4f} "
        f"Energy_R2={metrics_reg['energy_kcal']['R2']:.4f}"
    )


# ==================================================
# Summary
# ==================================================

tasks = ["Group1_broad", "Fermented_binary"] + TARGETS

metric_map = {
    "Group1_broad": ["ACC", "AUC", "F1", "SP", "SE"],
    "Fermented_binary": ["ACC", "AUC", "F1", "SP", "SE"],
}

for t in TARGETS:
    metric_map[t] = ["R2", "RMSE"]

summary_rows = []

for task in tasks:
    for metric in metric_map[task]:
        values = [
            r["value"]
            for r in fold_rows
            if r["task"] == task and r["metric"] == metric
        ]

        values = np.array(values, dtype=float)

        summary_rows.append({
            "fold": "mean",
            "task": task,
            "metric": metric,
            "value": np.nanmean(values)
        })

        summary_rows.append({
            "fold": "std",
            "task": task,
            "metric": metric,
            "value": np.nanstd(values)
        })


# ==================================================
# Save CSV
# ==================================================

out_path = f"{OUT}/darknet_xd_all_metrics3.csv"

with open(out_path, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "fold",
            "task",
            "metric",
            "value",
            "model",
            "top_known",
            "top_dark",
            "loss_g1",
            "loss_xgb_distill",
            "loss_fe",
            "loss_reg",
            "fusion_deep",
            "fusion_xgb",
            "n_samples"
        ]
    )

    writer.writeheader()

    for row in fold_rows:
        writer.writerow({
            "fold": row["fold"],
            "task": row["task"],
            "metric": row["metric"],
            "value": f"{row['value']:.6f}",
            "model": "FoodDarkNet-XD",
            "top_known": TOP_KNOWN,
            "top_dark": TOP_DARK,
            "loss_g1": LOSS_G1,
            "loss_xgb_distill": LOSS_XGB_DISTILL,
            "loss_fe": LOSS_FE,
            "loss_reg": LOSS_REG,
            "fusion_deep": FUSION_DEEP,
            "fusion_xgb": FUSION_XGB,
            "n_samples": len(valid)
        })

    for row in summary_rows:
        writer.writerow({
            "fold": row["fold"],
            "task": row["task"],
            "metric": row["metric"],
            "value": f"{row['value']:.6f}",
            "model": "FoodDarkNet-XD",
            "top_known": TOP_KNOWN,
            "top_dark": TOP_DARK,
            "loss_g1": LOSS_G1,
            "loss_xgb_distill": LOSS_XGB_DISTILL,
            "loss_fe": LOSS_FE,
            "loss_reg": LOSS_REG,
            "fusion_deep": FUSION_DEEP,
            "fusion_xgb": FUSION_XGB,
            "n_samples": len(valid)
        })


print(f"\nSaved CSV: {out_path}")

print("\nFinal summary:")

for task in tasks:
    print(f"\n{task}")

    for metric in metric_map[task]:
        values = [
            r["value"]
            for r in fold_rows
            if r["task"] == task and r["metric"] == metric
        ]

        values = np.array(values, dtype=float)

        print(
            f"  {metric}: "
            f"{np.nanmean(values):.4f} ± {np.nanstd(values):.4f}"
        )