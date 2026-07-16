# -*- coding: utf-8 -*-
"""
train_extension2.py
Parts:
  A: Equal-count ablation (RF + MLP): known-500, dark-500, known-all, dark-equal, dark-4500
  B: Nutrition regression R2/RMSE (RF, XGBoost, MLP on top feature sets)
  C: LOSO validation with XGBoost (5 studies)
  D: SHAP analysis with XGBoost
All results appended as new sheets to results_all.xlsx
"""
import numpy as np
import csv, os, warnings
warnings.filterwarnings("ignore")
from collections import Counter
from scipy import sparse
from sklearn.model_selection import StratifiedKFold, KFold, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (accuracy_score, f1_score, recall_score,
                              roc_auc_score, confusion_matrix,
                              r2_score, mean_squared_error)
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier, XGBRegressor
import shap
import openpyxl
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter

DATA    = "/DATA/lxk/lxkzero/claude/food/data/GNPS_FoodOmics"
OUT_DIR = "/DATA/lxk/lxkzero/claude/food/new/code/02_modeling/model"
XLSX    = f"{OUT_DIR}/results_all.xlsx"
SEED    = 42; EPOCHS = 60; BATCH = 256; LR = 1e-3; MIN_CLASS = 20
NON_FOOD = {'TOP 8 Psoriasis feature - Unknown FeatureID=4262',
            'TOP19 Psoriasis feature - Unknown FeatureID=3668'}
TARGETS = ['energy_kcal','protein_g','fat_g','carb_g']
LOSO_STUDIES = ['Global FoodOmics_ONR_food','Global FoodOmics',
                'not entered','Cider Fermentation','Global FoodOmics_course']

device = torch.device("cpu")

# ── Excel styling ─────────────────────────────────────────────────────────────
HDR_FILL  = PatternFill("solid", fgColor="2166AC")
HDR_FONT  = Font(bold=True, color="FFFFFF", name="Times New Roman", size=11)
EVEN_FILL = PatternFill("solid", fgColor="EEF4FF")
ODD_FILL  = PatternFill("solid", fgColor="FFFFFF")
BODY_FONT = Font(name="Times New Roman", size=10)
CENTER    = Alignment(horizontal="center", vertical="center", wrap_text=True)
thin      = Side(style="thin", color="CCCCCC")
BORDER    = Border(left=thin, right=thin, top=thin, bottom=thin)

def write_sheet(wb, name, cols, rows_data):
    if name in wb.sheetnames:
        del wb[name]
    ws = wb.create_sheet(name)
    for ci, col in enumerate(cols, 1):
        c = ws.cell(1, ci, col)
        c.fill = HDR_FILL; c.font = HDR_FONT; c.alignment = CENTER; c.border = BORDER
    for ri, row in enumerate(rows_data, 2):
        fill = EVEN_FILL if ri % 2 == 0 else ODD_FILL
        for ci, col in enumerate(cols, 1):
            val = row.get(col, "")
            if isinstance(val, float): val = round(val, 4)
            c = ws.cell(ri, ci, val)
            c.fill = fill; c.font = BODY_FONT; c.alignment = CENTER; c.border = BORDER
    ws.freeze_panes = "A2"

# ── Metrics ───────────────────────────────────────────────────────────────────
def cls_metrics(y_true, y_pred, y_prob, n_cls):
    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, average="macro", zero_division=0)
    se  = recall_score(y_true, y_pred, average="macro", zero_division=0)
    cm  = confusion_matrix(y_true, y_pred, labels=np.arange(n_cls))
    sp_list = []
    for i in range(n_cls):
        tp=cm[i,i]; fn=cm[i,:].sum()-tp; fp=cm[:,i].sum()-tp
        tn=cm.sum()-tp-fn-fp
        sp_list.append(tn/(tn+fp+1e-8))
    sp = float(np.mean(sp_list))
    try:
        auc = float(roc_auc_score(y_true, y_prob[:,1] if n_cls==2 else y_prob,
                                   multi_class="ovr" if n_cls>2 else "raise", average="macro"))
    except: auc = float("nan")
    return acc, f1, se, sp, auc

# ── Load data ─────────────────────────────────────────────────────────────────
print("Loading raw data...")
mat_full = sparse.load_npz(f"{DATA}/feature_matrix_filtered.npz").tocsr()
labels_raw = list(csv.DictReader(open(f"{DATA}/food_samples_labels.tsv"), delimiter="\t"))
all_features_raw = list(csv.DictReader(open(f"{DATA}/feature_matrix_features.txt"), delimiter="\t"))
freq_mask = np.load(f"{DATA}/feature_freq_mask.npy")
features  = [all_features_raw[i] for i in range(len(all_features_raw)) if freq_mask[i]]
meta = {}
for row in csv.DictReader(open(f"{DATA}/gfop_foodomics_multiproject_metadata.txt"), delimiter="\t"):
    meta[row["filename"]] = row
nutr = {}
for row in csv.DictReader(open(f"{DATA}/sample_nutrition_labels_extended.tsv"), delimiter="\t"):
    d = {}
    for t in TARGETS:
        try: d[t] = float(row[t])
        except: d[t] = float("nan")
    nutr[row["filename"]] = d

is_known = np.array([f["library_id"] not in ("N/A","","nan") and
                     f["library_id"] not in NON_FOOD for f in features], dtype=bool)
freq = np.asarray(mat_full.sum(axis=0)).ravel()
known_cols = np.where(is_known)[0]
dark_cols  = np.where(~is_known)[0]
N_KNOWN_ALL = len(known_cols)
print(f"Known: {N_KNOWN_ALL}, Dark: {len(dark_cols)}")

def top_idx(cols, n): return cols[np.argsort(freq[cols])[::-1][:n]]

known500_idx  = top_idx(known_cols, 500)
known_all_idx = top_idx(known_cols, N_KNOWN_ALL)
dark500_idx   = top_idx(dark_cols, 500)
dark_eq_idx   = top_idx(dark_cols, N_KNOWN_ALL)
dark4500_idx  = top_idx(dark_cols, 4500)
top5000_idx   = np.argsort(freq)[::-1][:5000]

# Group1 labels
bad   = {"","not entered","not collected","not provided"}
g1_raw = [r["sample_type_group1"].strip() for r in labels_raw]
fe_raw = [r["fermented"].strip() for r in labels_raw]
fn_all = [r.get("filename","") for r in labels_raw]
study_all = [meta.get(fn,{}).get("title","").strip() for fn in fn_all]

g1_keep = {k for k,v in Counter(v for v in g1_raw if v not in bad).items() if v >= MIN_CLASS}
g1_valid = [i for i,v in enumerate(g1_raw) if v in g1_keep and fe_raw[i] not in bad]

y_g1_raw = [g1_raw[i] for i in g1_valid]
le_g1 = LabelEncoder(); y_g1 = le_g1.fit_transform(y_g1_raw)
n_cls_g1 = len(le_g1.classes_)
print(f"G1 valid: {len(g1_valid)}, classes: {list(le_g1.classes_)}")

def Xmat(idx_arr, valid_rows):
    return mat_full[valid_rows][:, idx_arr].toarray().astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# PART A: Equal-count ablation (RF + MLP), Group1, 5-fold CV
# ══════════════════════════════════════════════════════════════════════════════
print("\n=== PART A: Ablation ===")
kf5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

class SimpleMLP(nn.Module):
    def __init__(self, in_dim, n_cls):
        super().__init__()
        h = min(512, max(64, in_dim))
        self.net = nn.Sequential(
            nn.Linear(in_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(h, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Linear(128, n_cls))
    def forward(self, x): return self.net(x)

def train_mlp_fold(X_tr, y_tr, X_te, cw, n_cls):
    model = SimpleMLP(X_tr.shape[1], n_cls)
    sc = StandardScaler()
    Xtr_s = torch.tensor(sc.fit_transform(X_tr), dtype=torch.float32)
    Xte_s = torch.tensor(sc.transform(X_te), dtype=torch.float32)
    ds = TensorDataset(Xtr_s, torch.tensor(y_tr, dtype=torch.long))
    loader = DataLoader(ds, batch_size=BATCH, shuffle=True)
    wt = torch.tensor(cw, dtype=torch.float32)
    ce = nn.CrossEntropyLoss(weight=wt)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    for _ in range(EPOCHS):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            ce(model(xb), yb).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sch.step()
    model.eval()
    with torch.no_grad():
        prob = F.softmax(model(Xte_s), dim=1).numpy()
    return prob.argmax(1), prob

def run_ablation_rf(label, feat_idx, n_feats):
    X = Xmat(feat_idx, g1_valid)
    accs, f1s, ses, sps, aucs = [], [], [], [], []
    for tr, te in kf5.split(X, y_g1):
        cw = compute_class_weight("balanced", classes=np.arange(n_cls_g1), y=y_g1[tr])
        clf = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                     n_jobs=-1, random_state=SEED)
        clf.fit(X[tr], y_g1[tr])
        pred = clf.predict(X[te]); prob = clf.predict_proba(X[te])
        a,f,se,sp,au = cls_metrics(y_g1[te], pred, prob, n_cls_g1)
        accs.append(a); f1s.append(f); ses.append(se); sps.append(sp); aucs.append(au)
    r = {"model": label, "task": "Group1_broad", "n_feats": n_feats,
         "ACC": float(np.mean(accs)), "ACC_std": float(np.std(accs)),
         "F1": float(np.mean(f1s)),  "F1_std":  float(np.std(f1s)),
         "SE": float(np.mean(ses)),  "SP": float(np.mean(sps)),
         "AUC": float(np.nanmean(aucs))}
    print(f"  {label}: F1={r['F1']:.4f}±{r['F1_std']:.4f} ACC={r['ACC']:.4f} AUC={r['AUC']:.4f}")
    return r

def run_ablation_mlp(label, feat_idx, n_feats):
    X = Xmat(feat_idx, g1_valid)
    accs, f1s, ses, sps, aucs = [], [], [], [], []
    for tr, te in kf5.split(X, y_g1):
        cw = compute_class_weight("balanced", classes=np.arange(n_cls_g1), y=y_g1[tr])
        pred, prob = train_mlp_fold(X[tr], y_g1[tr], X[te], cw, n_cls_g1)
        a,f,se,sp,au = cls_metrics(y_g1[te], pred, prob, n_cls_g1)
        accs.append(a); f1s.append(f); ses.append(se); sps.append(sp); aucs.append(au)
    r = {"model": label, "task": "Group1_broad", "n_feats": n_feats,
         "ACC": float(np.mean(accs)), "ACC_std": float(np.std(accs)),
         "F1": float(np.mean(f1s)),  "F1_std":  float(np.std(f1s)),
         "SE": float(np.mean(ses)),  "SP": float(np.mean(sps)),
         "AUC": float(np.nanmean(aucs))}
    print(f"  {label}: F1={r['F1']:.4f}±{r['F1_std']:.4f} ACC={r['ACC']:.4f} AUC={r['AUC']:.4f}")
    return r

ablation_rows = []
ablation_rows.append(run_ablation_rf("H_known-500_RF",  known500_idx,  500))
ablation_rows.append(run_ablation_rf("I_dark-500_RF",   dark500_idx,   500))
ablation_rows.append(run_ablation_rf("J_known-all_RF",  known_all_idx, N_KNOWN_ALL))
ablation_rows.append(run_ablation_rf("K_dark-equal_RF", dark_eq_idx,   N_KNOWN_ALL))
ablation_rows.append(run_ablation_rf("L_dark-4500_RF",  dark4500_idx,  4500))
ablation_rows.append(run_ablation_mlp("M_known-500_MLP",  known500_idx,  500))
ablation_rows.append(run_ablation_mlp("N_dark-500_MLP",   dark500_idx,   500))
ablation_rows.append(run_ablation_mlp("O_known-all_MLP",  known_all_idx, N_KNOWN_ALL))
ablation_rows.append(run_ablation_mlp("P_dark-equal_MLP", dark_eq_idx,   N_KNOWN_ALL))
ablation_rows.append(run_ablation_mlp("Q_dark-4500_MLP",  dark4500_idx,  4500))

# Save Part A immediately
_wb = openpyxl.load_workbook(XLSX)
write_sheet(_wb, "Ablation_equal",
    ["model","task","n_feats","ACC","ACC_std","F1","F1_std","SE","SP","AUC"], ablation_rows)
_wb.save(XLSX); print("  [Saved Part A]")

# ══════════════════════════════════════════════════════════════════════════════
# PART B: Nutrition regression R² and RMSE
# Models: RF, XGBoost, MLP on known-500, dark-500, dark-4500, top-5000
# ══════════════════════════════════════════════════════════════════════════════
print("\n=== PART B: Nutrition Regression ===")

# Build nutrition-valid index (need >=1 non-NaN target, be in g1_valid)
nutr_valid = []
for i in g1_valid:
    fn = fn_all[i]
    if fn in nutr and any(not np.isnan(nutr[fn].get(t, float("nan"))) for t in TARGETS):
        nutr_valid.append(i)
print(f"Nutrition-valid samples: {len(nutr_valid)}")

Y_nutr = np.full((len(nutr_valid), len(TARGETS)), float("nan"), dtype=np.float32)
for j, i in enumerate(nutr_valid):
    fn = fn_all[i]
    for k, t in enumerate(TARGETS):
        Y_nutr[j, k] = nutr[fn].get(t, float("nan"))

kf_reg = KFold(n_splits=5, shuffle=True, random_state=SEED)

def run_reg_rf(label, feat_idx):
    X = mat_full[nutr_valid][:, feat_idx].toarray().astype(np.float32)
    rows = []
    for k, t in enumerate(TARGETS):
        mask = ~np.isnan(Y_nutr[:, k])
        Xk, yk = X[mask], Y_nutr[mask, k]
        r2s, rmses = [], []
        for tr, te in kf_reg.split(Xk):
            reg = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=SEED)
            reg.fit(Xk[tr], yk[tr])
            pred = reg.predict(Xk[te])
            r2s.append(r2_score(yk[te], pred))
            rmses.append(float(np.sqrt(mean_squared_error(yk[te], pred))))
        rows.append({"model": label, "target": t,
                     "R2": float(np.mean(r2s)), "R2_std": float(np.std(r2s)),
                     "RMSE": float(np.mean(rmses)), "RMSE_std": float(np.std(rmses))})
        print(f"  {label} {t}: R2={rows[-1]['R2']:.4f}±{rows[-1]['R2_std']:.4f} RMSE={rows[-1]['RMSE']:.2f}")
    return rows

def run_reg_xgb(label, feat_idx):
    X = mat_full[nutr_valid][:, feat_idx].toarray().astype(np.float32)
    rows = []
    for k, t in enumerate(TARGETS):
        mask = ~np.isnan(Y_nutr[:, k])
        Xk, yk = X[mask], Y_nutr[mask, k]
        r2s, rmses = [], []
        for tr, te in kf_reg.split(Xk):
            reg = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                               subsample=0.8, colsample_bytree=0.5,
                               n_jobs=-1, random_state=SEED, verbosity=0)
            reg.fit(Xk[tr], yk[tr])
            pred = reg.predict(Xk[te])
            r2s.append(r2_score(yk[te], pred))
            rmses.append(float(np.sqrt(mean_squared_error(yk[te], pred))))
        rows.append({"model": label, "target": t,
                     "R2": float(np.mean(r2s)), "R2_std": float(np.std(r2s)),
                     "RMSE": float(np.mean(rmses)), "RMSE_std": float(np.std(rmses))})
        print(f"  {label} {t}: R2={rows[-1]['R2']:.4f}±{rows[-1]['R2_std']:.4f} RMSE={rows[-1]['RMSE']:.2f}")
    return rows

class MLPReg(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        h = min(512, max(64, in_dim))
        self.net = nn.Sequential(
            nn.Linear(in_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(h, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Linear(128, 1))
    def forward(self, x): return self.net(x).squeeze(1)

def run_reg_mlp(label, feat_idx):
    X = mat_full[nutr_valid][:, feat_idx].toarray().astype(np.float32)
    rows = []
    for k, t in enumerate(TARGETS):
        mask = ~np.isnan(Y_nutr[:, k])
        Xk, yk = X[mask], Y_nutr[mask, k]
        r2s, rmses = [], []
        for tr, te in kf_reg.split(Xk):
            sc = StandardScaler()
            Xtr_s = torch.tensor(sc.fit_transform(Xk[tr]), dtype=torch.float32)
            Xte_s = torch.tensor(sc.transform(Xk[te]), dtype=torch.float32)
            ym, ys = yk[tr].mean(), yk[tr].std()+1e-8
            ytr_n = torch.tensor((yk[tr]-ym)/ys, dtype=torch.float32)
            ds = TensorDataset(Xtr_s, ytr_n)
            loader = DataLoader(ds, batch_size=BATCH, shuffle=True)
            model = MLPReg(Xk.shape[1])
            opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
            mse_fn = nn.MSELoss()
            for _ in range(EPOCHS):
                model.train()
                for xb, yb in loader:
                    opt.zero_grad(); mse_fn(model(xb), yb).backward(); opt.step()
                sch.step()
            model.eval()
            with torch.no_grad():
                pred = (model(Xte_s).numpy() * ys + ym)
            r2s.append(r2_score(yk[te], pred))
            rmses.append(float(np.sqrt(mean_squared_error(yk[te], pred))))
        rows.append({"model": label, "target": t,
                     "R2": float(np.mean(r2s)), "R2_std": float(np.std(r2s)),
                     "RMSE": float(np.mean(rmses)), "RMSE_std": float(np.std(rmses))})
        print(f"  {label} {t}: R2={rows[-1]['R2']:.4f}±{rows[-1]['R2_std']:.4f} RMSE={rows[-1]['RMSE']:.2f}")
    return rows

reg_rows = []
for fn, idx in [("RF_known-500", known500_idx), ("RF_dark-500", dark500_idx),
                ("RF_dark-4500", dark4500_idx), ("RF_top5000", top5000_idx)]:
    reg_rows.extend(run_reg_rf(fn, idx))
for fn, idx in [("XGB_known-500", known500_idx), ("XGB_dark-500", dark500_idx),
                ("XGB_dark-4500", dark4500_idx), ("XGB_top5000", top5000_idx)]:
    reg_rows.extend(run_reg_xgb(fn, idx))
for fn, idx in [("MLP_known-500", known500_idx), ("MLP_dark-500", dark500_idx),
                ("MLP_dark-4500", dark4500_idx), ("MLP_top5000", top5000_idx)]:
    reg_rows.extend(run_reg_mlp(fn, idx))

# Save Part B immediately
_wb = openpyxl.load_workbook(XLSX)
write_sheet(_wb, "Nutrition_Regression",
    ["model","target","R2","R2_std","RMSE","RMSE_std"], reg_rows)
_wb.save(XLSX); print("  [Saved Part B]")

# ══════════════════════════════════════════════════════════════════════════════
# PART C: LOSO validation with XGBoost (top-5000 features)
# ══════════════════════════════════════════════════════════════════════════════
print("\n=== PART C: LOSO ===")

X_top5k_all = mat_full[:, top5000_idx].toarray().astype(np.float32)

loso_rows = []
for test_study in LOSO_STUDIES:
    tr_idx = [i for i in range(len(labels_raw))
              if study_all[i] != test_study and g1_raw[i] in g1_keep and fe_raw[i] not in bad]
    te_idx = [i for i in range(len(labels_raw))
              if study_all[i] == test_study and g1_raw[i] not in bad]
    if len(te_idx) == 0:
        print(f"  {test_study}: no test samples, skip"); continue

    tr_counts = Counter(g1_raw[i] for i in tr_idx)
    te_counts = Counter(g1_raw[i] for i in te_idx)
    shared = {k for k,v in tr_counts.items() if v >= 20} & \
             {k for k,v in te_counts.items() if v >= 1}
    tr_idx = [i for i in tr_idx if g1_raw[i] in shared]
    te_idx = [i for i in te_idx if g1_raw[i] in shared]
    print(f"  {test_study}: train={len(tr_idx)}, test={len(te_idx)}, classes={sorted(shared)}")
    if len(te_idx) < 5:
        print("  skip (too few test)"); continue
    if len(shared) < 2:
        print(f"  skip (only 1 class: {shared})"); continue

    le = LabelEncoder(); le.fit(sorted(shared))
    y_tr = le.transform([g1_raw[i] for i in tr_idx])
    y_te = le.transform([g1_raw[i] for i in te_idx])
    n_cls = len(shared)

    cw = compute_class_weight("balanced", classes=np.arange(n_cls), y=y_tr)
    sw = np.array([cw[y] for y in y_tr])
    obj = "binary:logistic" if n_cls == 2 else "multi:softprob"
    em  = "auc" if n_cls == 2 else "mlogloss"
    clf = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                        subsample=0.8, colsample_bytree=0.8,
                        objective=obj, eval_metric=em,
                        n_jobs=-1, random_state=SEED, verbosity=0)
    clf.fit(X_top5k_all[tr_idx], y_tr, sample_weight=sw)
    pred = clf.predict(X_top5k_all[te_idx])
    prob = clf.predict_proba(X_top5k_all[te_idx])
    acc, f1, se, sp, auc = cls_metrics(y_te, pred, prob, n_cls)
    print(f"    ACC={acc:.4f} F1={f1:.4f} SE={se:.4f} SP={sp:.4f} AUC={auc:.4f}")
    loso_rows.append({"test_study": test_study, "n_train": len(tr_idx),
                      "n_test": len(te_idx), "n_classes": n_cls,
                      "classes": "/".join(sorted(shared)),
                      "ACC": acc, "F1": f1, "SE": se, "SP": sp, "AUC": auc})

# Save Part C immediately
_wb = openpyxl.load_workbook(XLSX)
write_sheet(_wb, "LOSO_XGBoost",
    ["test_study","n_train","n_test","n_classes","classes","ACC","F1","SE","SP","AUC"], loso_rows)
_wb.save(XLSX); print("  [Saved Part C]")

# ══════════════════════════════════════════════════════════════════════════════
# PART D: SHAP with XGBoost (top-5000, Group1)
# ══════════════════════════════════════════════════════════════════════════════
print("\n=== PART D: SHAP ===")

X_g1_5k = X_top5k_all[g1_valid]
X_tr_shap, X_te_shap, y_tr_shap, y_te_shap = train_test_split(
    X_g1_5k, y_g1, test_size=0.2, random_state=SEED, stratify=y_g1)

cw_shap = compute_class_weight("balanced", classes=np.arange(n_cls_g1), y=y_tr_shap)
sw_shap = np.array([cw_shap[y] for y in y_tr_shap])
obj = "binary:logistic" if n_cls_g1==2 else "multi:softprob"
em  = "auc" if n_cls_g1==2 else "mlogloss"
clf_shap = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.5,
                         objective=obj, eval_metric=em,
                         n_jobs=-1, random_state=SEED, verbosity=0)
clf_shap.fit(X_tr_shap, y_tr_shap, sample_weight=sw_shap)

print("  Computing SHAP values (TreeExplainer)...")
explainer = shap.TreeExplainer(clf_shap)
# Use a subsample for speed (max 500 test samples)
n_shap = min(500, X_te_shap.shape[0])
rng = np.random.default_rng(SEED)
shap_idx = rng.choice(X_te_shap.shape[0], n_shap, replace=False)
shap_vals = explainer.shap_values(X_te_shap[shap_idx])

# Handle all shapes: list of 2D, single 2D, or 3D (n_samples, n_feats, n_classes)
if isinstance(shap_vals, list):
    # list of (n_samples, n_feats) — one per class
    mean_abs_shap = np.mean([np.abs(sv) for sv in shap_vals], axis=0).mean(axis=0)
elif shap_vals.ndim == 3:
    # (n_samples, n_feats, n_classes)
    mean_abs_shap = np.abs(shap_vals).mean(axis=2).mean(axis=0)
else:
    # (n_samples, n_feats)
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)

# Map feature index -> known/dark label
feat_labels = []
for i in top5000_idx:
    i = int(i)
    lid = features[i]["library_id"]
    pm  = features[i].get("parent_mass", features[i].get("mz","?"))
    kind = "known" if is_known[i] else "dark"
    feat_labels.append({"feat_idx": i, "kind": kind,
                        "parent_mass": pm, "library_id": lid[:60] if lid else ""})

sorted_fi = np.argsort(mean_abs_shap)[::-1].tolist()
shap_rows = []
for rank, fi in enumerate(sorted_fi):
    fi = int(fi)
    fl = feat_labels[fi]
    shap_rows.append({"rank": rank+1, "feat_col": fi,
                      "kind": fl["kind"], "parent_mass": fl["parent_mass"],
                      "library_id": fl["library_id"],
                      "mean_abs_shap": float(mean_abs_shap[fi])})

# Summary stats
known_mask_shap = np.array([feat_labels[fi]["kind"]=="known" for fi in range(len(feat_labels))])
dark_mask_shap  = ~known_mask_shap
total_shap      = mean_abs_shap.sum()
known_contrib   = mean_abs_shap[known_mask_shap].sum()
dark_contrib    = mean_abs_shap[dark_mask_shap].sum()
top20_kinds     = [feat_labels[fi]["kind"] for fi in np.argsort(mean_abs_shap)[::-1][:20]]
print(f"  Known contribution: {known_contrib/total_shap*100:.1f}%  "
      f"Dark contribution: {dark_contrib/total_shap*100:.1f}%")
print(f"  Top-20 dark count: {top20_kinds.count('dark')}/20")
print(f"  Top-1 feature: {shap_rows[0]}")

shap_summary = [
    {"metric": "n_known_feats", "value": int(known_mask_shap.sum())},
    {"metric": "n_dark_feats",  "value": int(dark_mask_shap.sum())},
    {"metric": "known_total_shap_pct", "value": round(known_contrib/total_shap*100, 2)},
    {"metric": "dark_total_shap_pct",  "value": round(dark_contrib/total_shap*100, 2)},
    {"metric": "top20_dark_count", "value": top20_kinds.count("dark")},
    {"metric": "top20_known_count","value": top20_kinds.count("known")},
    {"metric": "avg_shap_known", "value": round(float(mean_abs_shap[known_mask_shap].mean()), 6)},
    {"metric": "avg_shap_dark",  "value": round(float(mean_abs_shap[dark_mask_shap].mean()), 6)},
]


# ══════════════════════════════════════════════════════════════════════════════
# Save all results to results_all.xlsx (append new sheets, keep existing)
# ══════════════════════════════════════════════════════════════════════════════
print("\n=== Saving to Excel ===")
wb = openpyxl.load_workbook(XLSX)

# Sheet: Ablation_equal
write_sheet(wb, "Ablation_equal",
    ["model","task","n_feats","ACC","ACC_std","F1","F1_std","SE","SP","AUC"],
    ablation_rows)

# Sheet: Nutrition_Regression
write_sheet(wb, "Nutrition_Regression",
    ["model","target","R2","R2_std","RMSE","RMSE_std"],
    reg_rows)

# Sheet: LOSO_XGBoost
write_sheet(wb, "LOSO_XGBoost",
    ["test_study","n_train","n_test","n_classes","classes","ACC","F1","SE","SP","AUC"],
    loso_rows)

# Sheet: SHAP_top100 (top 100 features by mean |SHAP|)
write_sheet(wb, "SHAP_top100",
    ["rank","feat_col","kind","parent_mass","library_id","mean_abs_shap"],
    shap_rows[:100])

# Sheet: SHAP_summary
write_sheet(wb, "SHAP_summary",
    ["metric","value"],
    shap_summary)

wb.save(XLSX)
print(f"Saved: {XLSX}")
print(f"Sheets: {wb.sheetnames}")
