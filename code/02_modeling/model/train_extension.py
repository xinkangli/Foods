# -*- coding: utf-8 -*-
"""
train_extension.py — Extension experiments appended to results_all.xlsx

Parts:
  A: Feature-set ablation (Group1_broad, 8 models)
  B: Nutrition regression (RF, XGBoost, MLP, FoodDarkNet)
  C: LOSO validation with XGBoost
  D: SHAP analysis with XGBoost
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
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                              confusion_matrix, recall_score,
                              r2_score, mean_squared_error)
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from xgboost import XGBClassifier, XGBRegressor

import openpyxl
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter

# ── Config ────────────────────────────────────────────────────────────────────
DATA      = "/DATA/lxk/lxkzero/claude/food/data/GNPS_FoodOmics"
OUT_DIR   = "/DATA/lxk/lxkzero/claude/food/new/code/02_modeling/model"
OUT_XLSX  = f"{OUT_DIR}/results_all.xlsx"

TOP_KNOWN = 500
TOP_DARK  = 4500
TOP_N     = 5000
MIN_CLASS = 20
TEST_SIZE = 0.2
SEED      = 42
EPOCHS    = 80
BATCH     = 256
LR        = 1e-3
D_MODEL   = 128

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ── Excel styling ─────────────────────────────────────────────────────────────
HDR_FILL  = PatternFill("solid", fgColor="2166AC")
HDR_FONT  = Font(bold=True, color="FFFFFF", name="Times New Roman", size=11)
EVEN_FILL = PatternFill("solid", fgColor="EEF4FF")
ODD_FILL  = PatternFill("solid", fgColor="FFFFFF")
BODY_FONT = Font(name="Times New Roman", size=10)
CENTER    = Alignment(horizontal="center", vertical="center", wrap_text=True)
thin      = Side(style="thin", color="CCCCCC")
BORDER    = Border(left=thin, right=thin, top=thin, bottom=thin)

CLS_METRICS  = ["ACC", "AUC", "F1", "SE", "SP"]
REG_METRICS  = ["R2", "RMSE"]

def style_sheet(ws, cols, rows_data, widths=None):
    """Write header + body with blue header, alternating rows, Times New Roman."""
    for ci, col in enumerate(cols, 1):
        cell = ws.cell(row=1, column=ci, value=col)
        cell.fill = HDR_FILL; cell.font = HDR_FONT
        cell.alignment = CENTER; cell.border = BORDER
    for ri, row in enumerate(rows_data, 2):
        fill = EVEN_FILL if ri % 2 == 0 else ODD_FILL
        for ci, col in enumerate(cols, 1):
            val = row.get(col, "")
            if isinstance(val, float):
                val = round(val, 4)
            cell = ws.cell(row=ri, column=ci, value=val)
            cell.fill = fill; cell.font = BODY_FONT
            cell.alignment = CENTER; cell.border = BORDER
    if widths:
        for ci, col in enumerate(cols, 1):
            ws.column_dimensions[get_column_letter(ci)].width = widths.get(col, 12)
    ws.freeze_panes = "A2"

# ── Metrics helpers ───────────────────────────────────────────────────────────
def full_metrics(y_true, y_pred, y_prob, n_classes):
    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, average="macro", zero_division=0)
    se  = recall_score(y_true, y_pred, average="macro", zero_division=0)
    cm  = confusion_matrix(y_true, y_pred, labels=np.arange(n_classes))
    sp_list = []
    for i in range(n_classes):
        tp = cm[i, i]; fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp; tn = cm.sum() - tp - fn - fp
        sp_list.append(tn / (tn + fp + 1e-8))
    sp = float(np.mean(sp_list))
    try:
        if n_classes == 2:
            auc = float(roc_auc_score(y_true, y_prob[:, 1]))
        else:
            auc = float(roc_auc_score(y_true, y_prob,
                                       multi_class="ovr", average="macro"))
    except Exception:
        auc = float("nan")
    return {"ACC": acc, "AUC": auc, "F1": f1, "SP": sp, "SE": se}

# ── Neural network definitions ────────────────────────────────────────────────
class SimpleMLP(nn.Module):
    def __init__(self, in_dim, n_cls):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256),    nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128),    nn.BatchNorm1d(128), nn.ReLU(),
            nn.Linear(128, n_cls)
        )
    def forward(self, x): return self.net(x)

class ANN(nn.Module):
    def __init__(self, in_dim, n_cls):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128),    nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64),     nn.ReLU(),
            nn.Linear(64, n_cls)
        )
    def forward(self, x): return self.net(x)

class FoodTransformer(nn.Module):
    def __init__(self, in_dim, n_cls, d=128, nhead=4, nlayers=2):
        super().__init__()
        self.proj = nn.Linear(in_dim, d)
        enc_layer = nn.TransformerEncoderLayer(d_model=d, nhead=nhead,
                                               dim_feedforward=256, dropout=0.2,
                                               batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=nlayers)
        self.head = nn.Linear(d, n_cls)
    def forward(self, x):
        h = self.proj(x).unsqueeze(1)
        h = self.encoder(h).squeeze(1)
        return self.head(h)

class FoodDarkNetCA(nn.Module):
    """Cross-attention model (train3.py architecture)."""
    def __init__(self, n_known, n_dark, n_cls, d=D_MODEL):
        super().__init__()
        self.enc_known = nn.Sequential(
            nn.Linear(n_known, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.35),
            nn.Linear(256, d),       nn.BatchNorm1d(d),   nn.ReLU()
        )
        self.enc_dark = nn.Sequential(
            nn.Linear(n_dark, 512),  nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.35),
            nn.Linear(512, 256),     nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.25),
            nn.Linear(256, d),       nn.BatchNorm1d(d),   nn.ReLU()
        )
        self.q_kn = nn.Linear(d, d, bias=False); self.k_dk = nn.Linear(d, d, bias=False)
        self.v_dk = nn.Linear(d, d, bias=False); self.q_dk = nn.Linear(d, d, bias=False)
        self.k_kn = nn.Linear(d, d, bias=False); self.v_kn = nn.Linear(d, d, bias=False)
        self.scale = d ** -0.5
        self.norm_kn = nn.LayerNorm(d); self.norm_dk = nn.LayerNorm(d)
        self.fusion = nn.Sequential(
            nn.Linear(2*d, 256), nn.ReLU(), nn.Dropout(0.20),
            nn.Linear(256, 128), nn.ReLU()
        )
        self.head = nn.Linear(128, n_cls)

    def forward(self, xk, xd):
        hk = self.enc_known(xk).unsqueeze(1)
        hd = self.enc_dark(xd).unsqueeze(1)
        attn_kn = F.softmax(
            torch.bmm(self.q_kn(hk), self.k_dk(hd).transpose(1,2)) * self.scale, dim=-1)
        hk2 = self.norm_kn((hk + torch.bmm(attn_kn, self.v_dk(hd))).squeeze(1))
        attn_dk = F.softmax(
            torch.bmm(self.q_dk(hd), self.k_kn(hk).transpose(1,2)) * self.scale, dim=-1)
        hd2 = self.norm_dk((hd + torch.bmm(attn_dk, self.v_kn(hk))).squeeze(1))
        return self.head(self.fusion(torch.cat([hk2, hd2], dim=1)))

# ── NN regression models ──────────────────────────────────────────────────────
class SimpleMLPReg(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256),    nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128),    nn.BatchNorm1d(128), nn.ReLU(),
            nn.Linear(128, 1)
        )
    def forward(self, x): return self.net(x).squeeze(1)

class FoodDarkNetCAReg(nn.Module):
    def __init__(self, n_known, n_dark, d=D_MODEL):
        super().__init__()
        self.enc_known = nn.Sequential(
            nn.Linear(n_known, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.35),
            nn.Linear(256, d),       nn.BatchNorm1d(d),   nn.ReLU()
        )
        self.enc_dark = nn.Sequential(
            nn.Linear(n_dark, 512),  nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.35),
            nn.Linear(512, 256),     nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.25),
            nn.Linear(256, d),       nn.BatchNorm1d(d),   nn.ReLU()
        )
        self.q_kn = nn.Linear(d, d, bias=False); self.k_dk = nn.Linear(d, d, bias=False)
        self.v_dk = nn.Linear(d, d, bias=False); self.q_dk = nn.Linear(d, d, bias=False)
        self.k_kn = nn.Linear(d, d, bias=False); self.v_kn = nn.Linear(d, d, bias=False)
        self.scale = d ** -0.5
        self.norm_kn = nn.LayerNorm(d); self.norm_dk = nn.LayerNorm(d)
        self.fusion = nn.Sequential(
            nn.Linear(2*d, 256), nn.ReLU(), nn.Dropout(0.20),
            nn.Linear(256, 128), nn.ReLU()
        )
        self.head = nn.Linear(128, 1)

    def forward(self, xk, xd):
        hk = self.enc_known(xk).unsqueeze(1)
        hd = self.enc_dark(xd).unsqueeze(1)
        attn_kn = F.softmax(
            torch.bmm(self.q_kn(hk), self.k_dk(hd).transpose(1,2)) * self.scale, dim=-1)
        hk2 = self.norm_kn((hk + torch.bmm(attn_kn, self.v_dk(hd))).squeeze(1))
        attn_dk = F.softmax(
            torch.bmm(self.q_dk(hd), self.k_kn(hk).transpose(1,2)) * self.scale, dim=-1)
        hd2 = self.norm_dk((hd + torch.bmm(attn_dk, self.v_kn(hk))).squeeze(1))
        return self.head(self.fusion(torch.cat([hk2, hd2], dim=1))).squeeze(1)

# ── NN training helpers ───────────────────────────────────────────────────────
def train_nn_cls(model, X_tr, y_tr, X_te, cw, epochs=EPOCHS,
                 use_two_inputs=False, X2_tr=None, X2_te=None):
    model = model.to(device)
    sc = StandardScaler()
    Xtr_s = torch.tensor(sc.fit_transform(X_tr), dtype=torch.float32)
    Xte_s = torch.tensor(sc.transform(X_te),     dtype=torch.float32)
    if use_two_inputs:
        sc2 = StandardScaler()
        X2tr_s = torch.tensor(sc2.fit_transform(X2_tr), dtype=torch.float32)
        X2te_s = torch.tensor(sc2.transform(X2_te),     dtype=torch.float32)
        ds = TensorDataset(Xtr_s, X2tr_s, torch.tensor(y_tr, dtype=torch.long))
    else:
        ds = TensorDataset(Xtr_s, torch.tensor(y_tr, dtype=torch.long))
    loader = DataLoader(ds, batch_size=BATCH, shuffle=True)
    wt  = torch.tensor(cw, dtype=torch.float32).to(device)
    ce  = nn.CrossEntropyLoss(weight=wt)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for ep in range(epochs):
        model.train()
        for batch in loader:
            opt.zero_grad()
            if use_two_inputs:
                xb, x2b, yb = batch
                out = model(xb.to(device), x2b.to(device))
            else:
                xb, yb = batch
                out = model(xb.to(device))
            ce(out, yb.to(device)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sch.step()
    model.eval()
    with torch.no_grad():
        if use_two_inputs:
            logits = model(Xte_s.to(device), X2te_s.to(device))
        else:
            logits = model(Xte_s.to(device))
    prob = F.softmax(logits, dim=1).cpu().numpy()
    return prob.argmax(axis=1), prob

def train_nn_reg(model, X_tr, y_tr, X_te, epochs=EPOCHS,
                 use_two_inputs=False, X2_tr=None, X2_te=None):
    model = model.to(device)
    sc = StandardScaler()
    Xtr_s = torch.tensor(sc.fit_transform(X_tr), dtype=torch.float32)
    Xte_s = torch.tensor(sc.transform(X_te),     dtype=torch.float32)
    yt    = torch.tensor(y_tr, dtype=torch.float32)
    if use_two_inputs:
        sc2 = StandardScaler()
        X2tr_s = torch.tensor(sc2.fit_transform(X2_tr), dtype=torch.float32)
        X2te_s = torch.tensor(sc2.transform(X2_te),     dtype=torch.float32)
        ds = TensorDataset(Xtr_s, X2tr_s, yt)
    else:
        ds = TensorDataset(Xtr_s, yt)
    loader = DataLoader(ds, batch_size=BATCH, shuffle=True)
    mse_fn = nn.MSELoss()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for ep in range(epochs):
        model.train()
        for batch in loader:
            opt.zero_grad()
            if use_two_inputs:
                xb, x2b, yb = batch
                out = model(xb.to(device), x2b.to(device))
            else:
                xb, yb = batch
                out = model(xb.to(device))
            mse_fn(out, yb.to(device)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sch.step()
    model.eval()
    with torch.no_grad():
        if use_two_inputs:
            preds = model(Xte_s.to(device), X2te_s.to(device))
        else:
            preds = model(Xte_s.to(device))
    return preds.cpu().numpy()

# ══════════════════════════════════════════════════════════════════════════════
# Load base data
# ══════════════════════════════════════════════════════════════════════════════
print("Loading data...")
mat_full = sparse.load_npz(f"{DATA}/feature_matrix_filtered.npz").tocsr()

labels_raw = []
with open(f"{DATA}/food_samples_labels.tsv") as f:
    for row in csv.DictReader(f, delimiter="\t"):
        labels_raw.append(row)

all_features = []
with open(f"{DATA}/feature_matrix_features.txt") as f:
    for row in csv.DictReader(f, delimiter="\t"):
        all_features.append(row)

freq_mask = np.load(f"{DATA}/feature_freq_mask.npy")
features  = [all_features[i] for i in range(len(all_features)) if freq_mask[i]]
is_known  = np.array(
    [f["library_id"] not in ("N/A", "", "nan") for f in features], dtype=bool)
parent_masses = np.array(
    [float(f["parent_mass"]) if f["parent_mass"] not in ("N/A","","nan") else float("nan")
     for f in features])

freq = np.asarray(mat_full.sum(axis=0)).ravel()

known_cols    = np.where(is_known)[0]
dark_cols     = np.where(~is_known)[0]
top_known_idx = known_cols[np.argsort(freq[known_cols])[::-1][:TOP_KNOWN]]
top_dark_idx  = dark_cols[np.argsort(freq[dark_cols])[::-1][:TOP_DARK]]
top5000_idx   = np.argsort(freq)[::-1][:TOP_N]

# Pre-extract all feature matrices
Xk_all  = mat_full[:, top_known_idx].toarray().astype(np.float32)
Xd_all  = mat_full[:, top_dark_idx ].toarray().astype(np.float32)
X5k_all = mat_full[:, top5000_idx  ].toarray().astype(np.float32)

# Group1 labels
bad    = {"", "not entered", "not collected", "not provided"}
g1_raw = [r["sample_type_group1"].strip() for r in labels_raw]
fn_all = [r.get("filename", "") for r in labels_raw]

# Group1_broad valid indices (MIN_CLASS filter)
g1_keep  = {k for k, v in Counter(v for v in g1_raw if v not in bad).items() if v >= MIN_CLASS}
g1_valid = [i for i, v in enumerate(g1_raw) if v in g1_keep]
print(f"Group1_broad valid samples: {len(g1_valid)}")

y_g1_raw = [g1_raw[i] for i in g1_valid]
le_g1    = LabelEncoder(); y_g1 = le_g1.fit_transform(y_g1_raw)
n_cls_g1 = len(le_g1.classes_)

X5k_g1 = X5k_all[g1_valid]
Xk_g1  = Xk_all[g1_valid]
Xd_g1  = Xd_all[g1_valid]

X5k_tr, X5k_te, Xk_tr, Xk_te, Xd_tr, Xd_te, y_tr, y_te, idx_tr, idx_te = \
    train_test_split(X5k_g1, Xk_g1, Xd_g1, y_g1, np.arange(len(g1_valid)),
                     test_size=TEST_SIZE, random_state=SEED, stratify=y_g1)

cw_g1 = compute_class_weight("balanced", classes=np.arange(n_cls_g1), y=y_tr)

print(f"G1 train={len(y_tr)}, test={len(y_te)}, classes={n_cls_g1}")
