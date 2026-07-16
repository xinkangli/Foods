# -*- coding: utf-8 -*-
"""
Comprehensive model comparison across 4 tasks:
  Group1_broad, Group2_mid, Fermented_binary, Group3_fine

Models: RF, XGBoost, SVM, MLP, LogisticRegression, ANN, Transformer, FoodDarkNet (train3.py arch)

Metrics: ACC, AUC, F1, SP, SE
External validation: Italy_holdout, China_holdout, NonUSA_holdout

Output: model/results_all.xlsx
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
                              confusion_matrix, recall_score)
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from xgboost import XGBClassifier

import openpyxl
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter

# ── Config ────────────────────────────────────────────────────────────────────
DATA       = "/DATA/lxk/lxkzero/claude/food/data/GNPS_FoodOmics"
OUT_DIR    = "/DATA/lxk/lxkzero/claude/food/new/code/02_modeling/model"
os.makedirs(OUT_DIR, exist_ok=True)

TOP_KNOWN  = 500
TOP_DARK   = 4500
TOP_N      = 5000
MIN_CLASS  = 20
TEST_SIZE  = 0.2
SEED       = 42
EPOCHS     = 80
BATCH      = 256
LR         = 1e-3
D_MODEL    = 128

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ── Metrics helper ────────────────────────────────────────────────────────────
def full_metrics(y_true, y_pred, y_prob, n_classes):
    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, average="macro", zero_division=0)
    se  = recall_score(y_true, y_pred, average="macro", zero_division=0)
    cm  = confusion_matrix(y_true, y_pred, labels=np.arange(n_classes))
    sp_list = []
    for i in range(n_classes):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp
        sp_list.append(tn / (tn + fp + 1e-8))
    sp = float(np.mean(sp_list))
    try:
        if n_classes == 2:
            auc = float(roc_auc_score(y_true, y_prob[:, 1]))
        else:
            auc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
    except Exception:
        auc = float("nan")
    return {"ACC": acc, "AUC": auc, "F1": f1, "SP": sp, "SE": se}

# ── Load feature matrix ───────────────────────────────────────────────────────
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
is_known  = np.array([f["library_id"] not in ("N/A", "", "nan") for f in features], dtype=bool)

freq          = np.asarray(mat_full.sum(axis=0)).ravel()
known_cols    = np.where(is_known)[0]
dark_cols     = np.where(~is_known)[0]
top_known_idx = known_cols[np.argsort(freq[known_cols])[::-1][:TOP_KNOWN]]
top_dark_idx  = dark_cols[np.argsort(freq[dark_cols])[::-1][:TOP_DARK]]
top5000_idx   = np.argsort(freq)[::-1][:TOP_N]

Xk_all = mat_full[:, top_known_idx].toarray().astype(np.float32)
Xd_all = mat_full[:, top_dark_idx ].toarray().astype(np.float32)
X5k_all= mat_full[:, top5000_idx  ].toarray().astype(np.float32)

# meta for external splits
meta = {}
try:
    with open(f"{DATA}/gfop_foodomics_multiproject_metadata.txt") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            meta[row["filename"]] = row
except Exception:
    pass

bad = {"", "not entered", "not collected", "not provided"}

g1_raw  = [r["sample_type_group1"].strip() for r in labels_raw]
g2_raw  = [r["sample_type_group2"].strip() for r in labels_raw]
g3_raw  = [r["sample_type_group3"].strip() for r in labels_raw]
fe_raw  = [r["fermented"].strip()          for r in labels_raw]
fn_all  = [r.get("filename", "")           for r in labels_raw]
ctry_all= [meta.get(fn, {}).get("origin_country", "").strip() for fn in fn_all]

# ── Task definitions ──────────────────────────────────────────────────────────
TASK_DEFS = {
    "Group1_broad":   g1_raw,
    "Group2_mid":     g2_raw,
    "Group3_fine":    g3_raw,
    "Fermented_binary": fe_raw,
}

# ── Neural network models ─────────────────────────────────────────────────────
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
        h = self.proj(x).unsqueeze(1)          # (B,1,d)
        h = self.encoder(h).squeeze(1)
        return self.head(h)

class FoodDarkNetCA(nn.Module):
    """Cross-attention model from train3.py"""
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
        attn_kn = F.softmax(torch.bmm(self.q_kn(hk), self.k_dk(hd).transpose(1,2)) * self.scale, dim=-1)
        hk2 = self.norm_kn((hk + torch.bmm(attn_kn, self.v_dk(hd))).squeeze(1))
        attn_dk = F.softmax(torch.bmm(self.q_dk(hd), self.k_kn(hk).transpose(1,2)) * self.scale, dim=-1)
        hd2 = self.norm_dk((hd + torch.bmm(attn_dk, self.v_kn(hk))).squeeze(1))
        return self.head(self.fusion(torch.cat([hk2, hd2], dim=1)))

# ── Training helpers ──────────────────────────────────────────────────────────
def train_nn(model, X_tr, y_tr, X_te, cw, epochs=EPOCHS, use_two_inputs=False,
             X2_tr=None, X2_te=None):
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
    wt = torch.tensor(cw, dtype=torch.float32).to(device)
    ce = nn.CrossEntropyLoss(weight=wt)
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
    pred = prob.argmax(axis=1)
    return pred, prob

def run_all_models(X5k_tr, X5k_te, Xk_tr, Xk_te, Xd_tr, Xd_te,
                   y_tr, y_te, n_cls, cw, label):
    results = []

    def record(model_name, pred, prob):
        m = full_metrics(y_te, pred, prob, n_cls)
        print(f"  {model_name:<20} ACC={m['ACC']:.4f} F1={m['F1']:.4f} "
              f"AUC={m['AUC']:.4f} SE={m['SE']:.4f} SP={m['SP']:.4f}")
        m.update({"model": model_name, "task": label})
        results.append(m)

    # RF
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                 n_jobs=-1, random_state=SEED)
    rf.fit(X5k_tr, y_tr)
    record("RF", rf.predict(X5k_te), rf.predict_proba(X5k_te))

    # XGBoost
    sw = np.array([cw[y] for y in y_tr])
    obj = "binary:logistic" if n_cls == 2 else "multi:softprob"
    em  = "auc" if n_cls == 2 else "mlogloss"
    xbc = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                        subsample=0.8, colsample_bytree=0.5,
                        objective=obj, eval_metric=em,
                        n_jobs=-1, random_state=SEED, verbosity=0)
    xbc.fit(X5k_tr, y_tr, sample_weight=sw)
    record("XGBoost", xbc.predict(X5k_te), xbc.predict_proba(X5k_te))

    # SVM
    sc_svm = StandardScaler()
    Xtr_svm = sc_svm.fit_transform(X5k_tr)
    Xte_svm = sc_svm.transform(X5k_te)
    svm = SVC(kernel="rbf", class_weight="balanced", probability=True,
              C=1.0, random_state=SEED)
    svm.fit(Xtr_svm, y_tr)
    record("SVM", svm.predict(Xte_svm), svm.predict_proba(Xte_svm))

    # Logistic Regression
    lr_sc = StandardScaler()
    Xtr_lr = lr_sc.fit_transform(X5k_tr)
    Xte_lr = lr_sc.transform(X5k_te)
    lr = LogisticRegression(max_iter=1000, class_weight="balanced",
                            C=1.0, solver="lbfgs", multi_class="auto",
                            random_state=SEED, n_jobs=-1)
    lr.fit(Xtr_lr, y_tr)
    record("LogisticRegression", lr.predict(Xte_lr), lr.predict_proba(Xte_lr))

    # MLP
    pred, prob = train_nn(SimpleMLP(TOP_N, n_cls), X5k_tr, y_tr, X5k_te, cw)
    record("MLP", pred, prob)

    # ANN (shallower)
    pred, prob = train_nn(ANN(TOP_N, n_cls), X5k_tr, y_tr, X5k_te, cw)
    record("ANN", pred, prob)

    # Transformer
    pred, prob = train_nn(FoodTransformer(TOP_N, n_cls), X5k_tr, y_tr, X5k_te, cw)
    record("Transformer", pred, prob)

    # FoodDarkNet (CrossAttention from train3.py)
    pred, prob = train_nn(FoodDarkNetCA(TOP_KNOWN, TOP_DARK, n_cls),
                          Xk_tr, y_tr, Xk_te, cw,
                          use_two_inputs=True, X2_tr=Xd_tr, X2_te=Xd_te)
    record("FoodDarkNet", pred, prob)

    return results

# ══════════════════════════════════════════════════════════════════════════════
# Part 1: Internal train/test split for all 4 tasks
# ══════════════════════════════════════════════════════════════════════════════
all_results = []

for task_name, label_col in TASK_DEFS.items():
    print(f"\n{'='*60}\nTask: {task_name}")
    keep = {k for k, v in Counter(
        v for v in label_col if v not in bad).items() if v >= MIN_CLASS}
    valid = [i for i, v in enumerate(label_col) if v in keep]
    if len(valid) < 50:
        print(f"  SKIP — only {len(valid)} valid samples"); continue

    y_raw = [label_col[i] for i in valid]
    le = LabelEncoder(); y_enc = le.fit_transform(y_raw)
    n_cls = len(le.classes_)
    print(f"  n={len(valid)}, classes={list(le.classes_)}")

    X5k = X5k_all[valid]; Xk = Xk_all[valid]; Xd = Xd_all[valid]

    X5k_tr, X5k_te, Xk_tr, Xk_te, Xd_tr, Xd_te, y_tr, y_te = \
        train_test_split(X5k, Xk, Xd, y_enc,
                         test_size=TEST_SIZE, random_state=SEED, stratify=y_enc)

    cw = compute_class_weight("balanced", classes=np.arange(n_cls), y=y_tr)

    rows = run_all_models(X5k_tr, X5k_te, Xk_tr, Xk_te, Xd_tr, Xd_te,
                          y_tr, y_te, n_cls, cw, task_name)
    for r in rows:
        r["split"] = "internal"
        r["n_train"] = len(y_tr)
        r["n_test"]  = len(y_te)
        r["classes"] = str(list(le.classes_))
    all_results.extend(rows)

# ══════════════════════════════════════════════════════════════════════════════
# Part 2: External validation (Group1 only, same as original script)
# ══════════════════════════════════════════════════════════════════════════════
EXT_SPLITS = {
    "Italy_holdout":  ["Italy"],
    "China_holdout":  ["China"],
    "NonUSA_holdout": ["Italy","Mexico","China","Venezuela","Germany",
                       "Canada","France","Korea","Spain","southeast asia",
                       "India","Turkey","Malawi","Thailand","Chile","England"],
}

def build_geo_split(test_countries, min_train=MIN_CLASS, min_test=5):
    test_set = set(test_countries)
    tr_cands = [i for i, c in enumerate(ctry_all)
                if c not in test_set and g1_raw[i] not in bad and fe_raw[i] not in bad]
    te_cands = [i for i, c in enumerate(ctry_all)
                if c in test_set and g1_raw[i] not in bad]
    tr_valid = {k for k, v in Counter(g1_raw[i] for i in tr_cands).items() if v >= min_train}
    te_valid = {k for k, v in Counter(g1_raw[i] for i in te_cands).items() if v >= min_test}
    shared   = tr_valid & te_valid
    return ([i for i in tr_cands if g1_raw[i] in shared],
            [i for i in te_cands if g1_raw[i] in shared],
            sorted(shared))

for split_name, countries in EXT_SPLITS.items():
    print(f"\n{'='*60}\nExternal: {split_name}")
    tr_idx, te_idx, shared = build_geo_split(countries)
    if len(te_idx) < 10:
        print("  SKIP"); continue
    print(f"  train={len(tr_idx)}, test={len(te_idx)}, classes={shared}")

    le = LabelEncoder(); le.fit(shared)
    y_tr_e = le.transform([g1_raw[i] for i in tr_idx])
    y_te_e = le.transform([g1_raw[i] for i in te_idx])
    n_cls  = len(shared)
    cw_e   = compute_class_weight("balanced", classes=np.arange(n_cls), y=y_tr_e)

    X5k_tr_e = X5k_all[tr_idx]; X5k_te_e = X5k_all[te_idx]
    Xk_tr_e  = Xk_all[tr_idx];  Xk_te_e  = Xk_all[te_idx]
    Xd_tr_e  = Xd_all[tr_idx];  Xd_te_e  = Xd_all[te_idx]

    rows = run_all_models(X5k_tr_e, X5k_te_e, Xk_tr_e, Xk_te_e, Xd_tr_e, Xd_te_e,
                          y_tr_e, y_te_e, n_cls, cw_e, "Group1_broad")
    for r in rows:
        r["split"]   = split_name
        r["n_train"] = len(tr_idx)
        r["n_test"]  = len(te_idx)
        r["classes"] = str(shared)
    all_results.extend(rows)

# ══════════════════════════════════════════════════════════════════════════════
# Part 3: Write Excel
# ══════════════════════════════════════════════════════════════════════════════
print("\nWriting Excel...")

wb = openpyxl.Workbook()
wb.remove(wb.active)

COLS = ["task", "split", "model", "ACC", "AUC", "F1", "SE", "SP", "n_train", "n_test", "classes"]
METRICS = ["ACC", "AUC", "F1", "SE", "SP"]

HDR_FILL  = PatternFill("solid", fgColor="2166AC")
HDR_FONT  = Font(bold=True, color="FFFFFF", name="Times New Roman", size=11)
EVEN_FILL = PatternFill("solid", fgColor="EEF4FF")
ODD_FILL  = PatternFill("solid", fgColor="FFFFFF")
BODY_FONT = Font(name="Times New Roman", size=10)
CENTER    = Alignment(horizontal="center", vertical="center", wrap_text=True)
thin      = Side(style="thin", color="CCCCCC")
BORDER    = Border(left=thin, right=thin, top=thin, bottom=thin)

def style_sheet(ws, rows_data):
    # header
    for ci, col in enumerate(COLS, 1):
        cell = ws.cell(row=1, column=ci, value=col)
        cell.fill = HDR_FILL; cell.font = HDR_FONT
        cell.alignment = CENTER; cell.border = BORDER

    # body
    for ri, row in enumerate(rows_data, 2):
        fill = EVEN_FILL if ri % 2 == 0 else ODD_FILL
        for ci, col in enumerate(COLS, 1):
            val = row.get(col, "")
            if col in METRICS and isinstance(val, float):
                val = round(val, 4)
            cell = ws.cell(row=ri, column=ci, value=val)
            cell.fill = fill; cell.font = BODY_FONT
            cell.alignment = CENTER; cell.border = BORDER

    # column widths
    widths = {"task":18,"split":18,"model":20,"ACC":9,"AUC":9,"F1":9,"SE":9,"SP":9,
              "n_train":9,"n_test":9,"classes":40}
    for ci, col in enumerate(COLS, 1):
        ws.column_dimensions[get_column_letter(ci)].width = widths.get(col, 12)
    ws.freeze_panes = "A2"

# Sheet 1: All results
ws_all = wb.create_sheet("All Results")
style_sheet(ws_all, all_results)

# Sheet 2-5: per task (internal)
for task_name in TASK_DEFS.keys():
    rows = [r for r in all_results if r["task"] == task_name and r["split"] == "internal"]
    if not rows: continue
    ws = wb.create_sheet(task_name[:28])
    style_sheet(ws, rows)

# Sheet 6: External validation
ws_ext = wb.create_sheet("External Validation")
ext_rows = [r for r in all_results if r["split"] != "internal"]
style_sheet(ws_ext, ext_rows)

# Sheet 7: Summary (best model per task+split by F1)
ws_sum = wb.create_sheet("Summary")
summary_rows = []
task_splits = sorted(set((r["task"], r["split"]) for r in all_results))
for task, split in task_splits:
    sub = [r for r in all_results if r["task"] == task and r["split"] == split]
    if not sub: continue
    best = max(sub, key=lambda x: x.get("F1", 0))
    summary_rows.append(best)
style_sheet(ws_sum, summary_rows)

out_xlsx = f"{OUT_DIR}/results_all.xlsx"
wb.save(out_xlsx)
print(f"\nSaved: {out_xlsx}")
print(f"Total result rows: {len(all_results)}")
