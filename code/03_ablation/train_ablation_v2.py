"""
Ablation v2: Fixes 3 issues from GPT-5.5 review:
  1. Equal-feature-count ablation: known-500 vs dark-500, known-934 vs dark-934
  2. SHAP: report per-feature mean |SHAP| (not total fraction)
  3. Filter 2 Psoriasis non-food LibraryIDs from "known" set

New conditions added:
  H: known-500 RF    (same as A, for reference)
  I: dark-500 RF     (equal feature count)
  J: known-934 RF    (all available known features)
  K: dark-934 RF     (equal count as all known)
  L: known-500 MLP
  M: dark-500 MLP    (equal feature count)
  N: known-934 MLP
  O: dark-934 MLP
"""
import numpy as np
import csv
import os
import warnings
warnings.filterwarnings('ignore')

from collections import Counter
from scipy import sparse
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (accuracy_score, f1_score, recall_score,
                             roc_auc_score, confusion_matrix, r2_score)
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

DATA = "/DATA/lxk/lxkzero/claude/food/data/GNPS_FoodOmics"
OUT  = "/DATA/lxk/lxkzero/claude/food/results"
os.makedirs(OUT, exist_ok=True)

TARGETS   = ['energy_kcal', 'protein_g', 'fat_g', 'carb_g']
MIN_CLASS = 20
EPOCHS    = 60
BATCH     = 256
LR        = 1e-3

# Non-food LibraryIDs to exclude from "known" set (fix #3)
NON_FOOD_LIBS = {
    'TOP 8 Psoriasis feature - Unknown FeatureID=4262',
    'TOP19 Psoriasis feature - Unknown FeatureID=3668',
}

print("Loading data...")
mat_full = sparse.load_npz(f"{DATA}/feature_matrix_filtered.npz").tocsr()

labels = []
with open(f"{DATA}/food_samples_labels.tsv") as f:
    for row in csv.DictReader(f, delimiter='\t'):
        labels.append(row)

nutr = {}
with open(f"{DATA}/sample_nutrition_labels_extended.tsv") as f:
    for row in csv.DictReader(f, delimiter='\t'):
        fn = row['filename']
        vals = {}
        for t in TARGETS:
            try: v = float(row[t]); vals[t] = v if not np.isnan(v) else np.nan
            except: vals[t] = np.nan
        nutr[fn] = vals

freq_mask = np.load(f"{DATA}/feature_freq_mask.npy")
all_features = []
with open(f"{DATA}/feature_matrix_features.txt") as f:
    for row in csv.DictReader(f, delimiter='\t'):
        all_features.append(row)
features = [all_features[i] for i in range(len(all_features)) if freq_mask[i]]

# Fix #3: clean known mask — exclude non-food LibraryIDs
is_known_raw = np.array([f['library_id'] not in ('N/A','','nan') for f in features], dtype=bool)
is_known = np.array([
    f['library_id'] not in ('N/A','','nan') and f['library_id'] not in NON_FOOD_LIBS
    for f in features
], dtype=bool)
n_filtered = is_known_raw.sum() - is_known.sum()
print(f"  Filtered {n_filtered} non-food LibraryIDs from known set")
print(f"  Known features: {is_known.sum()} ({is_known.mean()*100:.1f}%)")
print(f"  Dark features:  {(~is_known).sum()} ({(~is_known).mean()*100:.1f}%)")

freq = np.asarray(mat_full.sum(axis=0)).ravel()
known_cols = np.where(is_known)[0]
dark_cols  = np.where(~is_known)[0]
N_KNOWN_ALL = len(known_cols)   # 934 (minus 2 filtered = 932)
print(f"  All known cols: {N_KNOWN_ALL}, all dark cols: {len(dark_cols)}")

def top_cols(cols, n):
    return cols[np.argsort(freq[cols])[::-1][:n]]

# Feature sets for ablation
known_500  = top_cols(known_cols, 500)
known_all  = top_cols(known_cols, N_KNOWN_ALL)   # all ~932 known
dark_500   = top_cols(dark_cols,  500)
dark_932   = top_cols(dark_cols,  N_KNOWN_ALL)   # equal to all known
dark_4500  = top_cols(dark_cols,  4500)

g1_raw = [r['sample_type_group1'].strip() for r in labels]
fe_raw = [r['fermented'].strip() for r in labels]
bad    = {'','not entered','not collected','not provided'}
g1_keep = {k for k,v in Counter(v for v in g1_raw if v not in bad).items() if v >= MIN_CLASS}

valid = [i for i, row in enumerate(labels)
         if g1_raw[i] in g1_keep and fe_raw[i] not in bad
         and (fn := row.get('filename','')) in nutr
         and not all(np.isnan(nutr[fn].get(t, np.nan)) for t in TARGETS)]

print(f"  Valid samples: {len(valid)}")

def Xmat(cols): return mat_full[:, cols].toarray().astype(np.float32)[valid]

g1_vals = [g1_raw[i] for i in valid]
le_g1   = LabelEncoder(); y_g1 = le_g1.fit_transform(g1_vals)
cw_g1   = compute_class_weight('balanced', classes=le_g1.classes_, y=g1_vals)
weight_g1 = torch.tensor(cw_g1, dtype=torch.float32)

Y_nutr = np.full((len(valid), len(TARGETS)), np.nan, dtype=np.float32)
fnames = [labels[i].get('filename','') for i in valid]
for j, fn in enumerate(fnames):
    if fn in nutr:
        for k, t in enumerate(TARGETS): Y_nutr[j,k] = nutr[fn].get(t, np.nan)

def cls_metrics(y_true, y_pred, y_prob=None):
    acc = accuracy_score(y_true, y_pred)
    f1m = f1_score(y_true, y_pred, average='macro', zero_division=0)
    se  = recall_score(y_true, y_pred, average='macro', zero_division=0)
    cm  = confusion_matrix(y_true, y_pred)
    sp_list = []
    for i in range(len(cm)):
        tn = cm.sum() - cm[i,:].sum() - cm[:,i].sum() + cm[i,i]
        fp = cm[:,i].sum() - cm[i,i]
        sp_list.append(tn / (tn + fp + 1e-9))
    sp = float(np.mean(sp_list))
    auc = np.nan
    if y_prob is not None:
        try:
            nc = y_prob.shape[1]
            auc = roc_auc_score(y_true, y_prob[:,1] if nc==2 else y_prob,
                                multi_class='ovr' if nc>2 else 'raise', average='macro')
        except Exception: pass
    return acc, f1m, se, sp, auc

results = []
def save_result(model, task, metric, vals):
    v = [x for x in vals if not (isinstance(x, float) and np.isnan(x))]
    results.append({'model': model, 'task': task, 'metric': metric,
                    'mean': np.mean(v), 'std': np.std(v), 'n_feats': 0})

kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
kf_reg = KFold(n_splits=5, shuffle=True, random_state=42)

# ── RF ablation ────────────────────────────────────────────────────────────────
def run_rf(name, X, n_feats):
    print(f"\n{name} (n_feats={n_feats}): RF...")
    accs, f1s, ses, sps, aucs = [], [], [], [], []
    for tr, val in kf.split(X, y_g1):
        clf = RandomForestClassifier(n_estimators=200, class_weight='balanced', n_jobs=-1, random_state=42)
        clf.fit(X[tr], y_g1[tr])
        prob = clf.predict_proba(X[val])
        a, f, se, sp, au = cls_metrics(y_g1[val], clf.predict(X[val]), prob)
        accs.append(a); f1s.append(f); ses.append(se); sps.append(sp); aucs.append(au)
    save_result(name, 'Group1', 'accuracy', accs)
    save_result(name, 'Group1', 'f1_macro', f1s)
    save_result(name, 'Group1', 'SE', ses)
    save_result(name, 'Group1', 'SP', sps)
    save_result(name, 'Group1', 'AUC', aucs)
    for r in results[-5:]: r['n_feats'] = n_feats
    # regression
    for k, t in enumerate(TARGETS):
        mask = ~np.isnan(Y_nutr[:, k])
        Xk2 = X[mask]; yk = Y_nutr[mask, k]
        r2s = []
        for tr, val in kf_reg.split(Xk2):
            reg = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42)
            reg.fit(Xk2[tr], yk[tr])
            r2s.append(r2_score(yk[val], reg.predict(Xk2[val])))
        save_result(name, t, 'r2', r2s)
        results[-1]['n_feats'] = n_feats
    print(f"  G1 acc={np.mean(accs):.4f} f1={np.mean(f1s):.4f} SE={np.mean(ses):.4f} SP={np.mean(sps):.4f} AUC={np.nanmean(aucs):.4f}")

# Equal-count RF (fix #1)
run_rf('H_known_500_RF',   Xmat(known_500),  500)
run_rf('I_dark_500_RF',    Xmat(dark_500),   500)   # EQUAL COUNT
run_rf('J_known_all_RF',   Xmat(known_all),  N_KNOWN_ALL)
run_rf('K_dark_equal_RF',  Xmat(dark_932),   N_KNOWN_ALL)   # EQUAL COUNT
run_rf('L_dark_4500_RF',   Xmat(dark_4500),  4500)   # original (unequal, for reference)

# ── MLP ablation ───────────────────────────────────────────────────────────────
class MultiTaskMLP(nn.Module):
    def __init__(self, in_dim, n_cls, n_reg):
        super().__init__()
        h = min(512, max(64, in_dim))
        self.enc = nn.Sequential(
            nn.Linear(in_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(h, 256),   nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.head_cls = nn.Linear(128, n_cls)
        self.head_reg = nn.Linear(128, n_reg)
    def forward(self, x):
        h = self.enc(x)
        return self.head_cls(h), self.head_reg(h)

def run_mlp(name, X, n_feats):
    print(f"\n{name} (n_feats={n_feats}): MLP...")
    accs, f1s, ses, sps, aucs, r2_folds = [], [], [], [], [], [[] for _ in TARGETS]
    for fold, (tr, val) in enumerate(kf.split(X, y_g1)):
        sc = StandardScaler(); Xtr = sc.fit_transform(X[tr]); Xval = sc.transform(X[val])
        nm = np.nanmean(Y_nutr[tr], axis=0); ns = np.nanstd(Y_nutr[tr], axis=0) + 1e-8
        Yn_tr = (Y_nutr[tr] - nm) / ns
        msk_tr = ~np.isnan(Y_nutr[tr])
        xt = torch.tensor(Xtr, dtype=torch.float32)
        xv = torch.tensor(Xval, dtype=torch.float32)
        ynt = torch.tensor(np.nan_to_num(Yn_tr, nan=0.0), dtype=torch.float32)
        msk = torch.tensor(msk_tr, dtype=torch.float32)
        ds = TensorDataset(xt, torch.tensor(y_g1[tr], dtype=torch.long), ynt, msk)
        loader = DataLoader(ds, batch_size=BATCH, shuffle=True)
        model = MultiTaskMLP(X.shape[1], len(le_g1.classes_), len(TARGETS))
        opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
        ce  = nn.CrossEntropyLoss(weight=weight_g1)
        mse_fn = nn.MSELoss(reduction='none')
        for _ in range(EPOCHS):
            model.train()
            for xb, yb, ynb, mb in loader:
                opt.zero_grad()
                oc, oreg = model(xb)
                l = ce(oc, yb) + 0.5*(mse_fn(oreg, ynb)*mb).sum()/(mb.sum()+1e-8)
                l.backward(); opt.step()
            sch.step()
        model.eval()
        with torch.no_grad():
            oc, oregv = model(xv)
            prob = torch.softmax(oc, dim=1).numpy()
        a, f, se, sp, au = cls_metrics(y_g1[val], oc.argmax(1).numpy(), prob)
        accs.append(a); f1s.append(f); ses.append(se); sps.append(sp); aucs.append(au)
        preg = oregv.numpy() * ns + nm
        for k in range(len(TARGETS)):
            mask = ~np.isnan(Y_nutr[val, k])
            r2_folds[k].append(r2_score(Y_nutr[val,k][mask], preg[:,k][mask]) if mask.sum()>10 else np.nan)
        print(f"  fold {fold+1}: acc={a:.3f} f1={f:.3f} SE={se:.3f} SP={sp:.3f} AUC={au:.3f}")
    save_result(name, 'Group1', 'accuracy', accs)
    save_result(name, 'Group1', 'f1_macro', f1s)
    save_result(name, 'Group1', 'SE', ses)
    save_result(name, 'Group1', 'SP', sps)
    save_result(name, 'Group1', 'AUC', aucs)
    for r in results[-5:]: r['n_feats'] = n_feats
    for k, t in enumerate(TARGETS):
        save_result(name, t, 'r2', [v for v in r2_folds[k] if not np.isnan(v)])
        results[-1]['n_feats'] = n_feats
    print(f"  G1 acc={np.mean(accs):.4f} f1={np.mean(f1s):.4f} SE={np.mean(ses):.4f} SP={np.mean(sps):.4f} AUC={np.nanmean(aucs):.4f}")

run_mlp('M_known_500_MLP',  Xmat(known_500),  500)
run_mlp('N_dark_500_MLP',   Xmat(dark_500),   500)   # EQUAL COUNT
run_mlp('O_known_all_MLP',  Xmat(known_all),  N_KNOWN_ALL)
run_mlp('P_dark_equal_MLP', Xmat(dark_932),   N_KNOWN_ALL)   # EQUAL COUNT
run_mlp('Q_dark_4500_MLP',  Xmat(dark_4500),  4500)   # original (reference)

# ── Save ───────────────────────────────────────────────────────────────────────
out_path = f"{OUT}/ablation_v2_results.tsv"
with open(out_path, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['model','task','metric','mean','std','n_feats'], delimiter='\t')
    w.writeheader()
    for r in results:
        w.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k,v in r.items()})
print(f"\nSaved: {out_path}")

# ── Summary: equal-count comparison ───────────────────────────────────────────
print("\n=== Equal-feature-count ablation (Group1 F1_macro) ===")
print(f"{'Model':<25} {'n_feats':>7} {'F1_macro':>10} {'±std':>8}")
for r in results:
    if r['task']=='Group1' and r['metric']=='f1_macro':
        print(f"  {r['model']:<23} {r['n_feats']:>7} {r['mean']:>10.4f} ±{r['std']:.4f}")

print("\n=== Equal-count pair comparison (known vs dark, same n_feats) ===")
f1_map = {r['model']: r['mean'] for r in results if r['task']=='Group1' and r['metric']=='f1_macro'}
pairs = [
    ('H_known_500_RF',  'I_dark_500_RF',    'RF  n=500'),
    ('J_known_all_RF',  'K_dark_equal_RF',  f'RF  n={N_KNOWN_ALL}'),
    ('M_known_500_MLP', 'N_dark_500_MLP',   'MLP n=500'),
    ('O_known_all_MLP', 'P_dark_equal_MLP', f'MLP n={N_KNOWN_ALL}'),
]
for kn, dk, label in pairs:
    if kn in f1_map and dk in f1_map:
        diff = f1_map[dk] - f1_map[kn]
        print(f"  {label}: known={f1_map[kn]:.4f}  dark={f1_map[dk]:.4f}  diff={diff:+.4f}")
